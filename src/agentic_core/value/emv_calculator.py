"""
EMV Calculator - Computes Expected Monetary/Economic Value

This is the core decision metric engine that handles:
- Outcome enumeration
- Probability estimation
- Payoff calculation
- Discounting
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import math


class OutcomeType(Enum):
    """Type of outcome."""
    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    NEUTRAL = "neutral"
    PARTIAL_FAILURE = "partial_failure"
    FAILURE = "failure"


@dataclass
class Outcome:
    """Represents a possible outcome of an action."""

    name: str
    value: float  # Monetary/economic value
    probability: float  # Probability of occurrence (0-1)
    outcome_type: OutcomeType = OutcomeType.NEUTRAL

    # Optional metadata
    description: str = ""
    confidence: float = 1.0  # Confidence in probability estimate
    time_to_realize: float = 0.0  # Steps until value realized

    # Conditional outcomes
    conditions: dict[str, Any] = field(default_factory=dict)
    dependent_outcomes: list[str] = field(default_factory=list)

    def expected_value(self) -> float:
        """Compute expected value of this outcome."""
        return self.value * self.probability

    def risk_adjusted_value(self, risk_aversion: float = 0.0) -> float:
        """Compute risk-adjusted expected value."""
        ev = self.expected_value()
        if self.value < 0:
            # Amplify negative outcomes based on risk aversion
            return ev * (1 + risk_aversion)
        return ev


@dataclass
class EMVConfig:
    """Configuration for EMV calculation."""

    # Discounting
    discount_rate: float = 0.99  # Per-step discount
    discount_type: str = "exponential"  # exponential, hyperbolic

    # Probability adjustments
    probability_floor: float = 0.001  # Minimum probability to consider
    probability_ceiling: float = 0.999  # Maximum probability
    use_log_probabilities: bool = False

    # Value adjustments
    value_scale: float = 1.0
    include_opportunity_cost: bool = True
    baseline_value: float = 0.0

    # Confidence weighting
    weight_by_confidence: bool = True
    min_confidence_weight: float = 0.1


class EMVCalculator:
    """
    Computes Expected Monetary/Economic Value for decisions.

    The EMV is the core metric for evaluating actions and outcomes.
    """

    def __init__(self, config: Optional[EMVConfig] = None):
        self.config = config or EMVConfig()
        self._outcome_registry: dict[str, list[Outcome]] = {}  # action -> outcomes
        self._probability_estimator: Optional[Callable[[str, dict], float]] = None
        self._value_estimator: Optional[Callable[[str, dict], float]] = None

    def set_probability_estimator(
        self,
        estimator: Callable[[str, dict], float],
    ) -> None:
        """Set function to estimate outcome probabilities."""
        self._probability_estimator = estimator

    def set_value_estimator(
        self,
        estimator: Callable[[str, dict], float],
    ) -> None:
        """Set function to estimate outcome values."""
        self._value_estimator = estimator

    def register_outcomes(self, action: str, outcomes: list[Outcome]) -> None:
        """Register possible outcomes for an action."""
        self._outcome_registry[action] = outcomes

    def compute_emv(
        self,
        outcomes: list[Outcome],
        context: Optional[dict[str, Any]] = None,
        time_horizon: int = 0,
    ) -> tuple[float, dict[str, Any]]:
        """
        Compute EMV for a set of outcomes.

        Args:
            outcomes: List of possible outcomes
            context: Context for probability/value estimation
            time_horizon: Steps into the future (for discounting)

        Returns:
            Tuple of (emv_value, details_dict)
        """
        if not outcomes:
            return 0.0, {"error": "no_outcomes"}

        context = context or {}
        total_emv = 0.0
        outcome_details = []

        # Validate probabilities sum to ~1
        total_prob = sum(o.probability for o in outcomes)
        if abs(total_prob - 1.0) > 0.1:
            # Normalize probabilities
            outcomes = [
                Outcome(
                    name=o.name,
                    value=o.value,
                    probability=o.probability / total_prob if total_prob > 0 else 1.0 / len(outcomes),
                    outcome_type=o.outcome_type,
                    confidence=o.confidence,
                    time_to_realize=o.time_to_realize,
                )
                for o in outcomes
            ]

        for outcome in outcomes:
            # Adjust probability
            prob = self._adjust_probability(outcome.probability, outcome, context)

            # Adjust value
            value = self._adjust_value(outcome.value, outcome, context)

            # Apply time discounting
            if time_horizon > 0 or outcome.time_to_realize > 0:
                total_time = time_horizon + outcome.time_to_realize
                discount = self._compute_discount(total_time)
                value *= discount

            # Compute expected value
            ev = value * prob

            # Apply confidence weighting
            if self.config.weight_by_confidence:
                confidence_weight = max(
                    self.config.min_confidence_weight,
                    outcome.confidence,
                )
                ev *= confidence_weight

            total_emv += ev
            outcome_details.append({
                "name": outcome.name,
                "probability": prob,
                "value": value,
                "expected_value": ev,
                "confidence": outcome.confidence,
            })

        # Apply baseline/opportunity cost
        if self.config.include_opportunity_cost:
            total_emv -= self.config.baseline_value

        details = {
            "emv": total_emv,
            "outcomes": outcome_details,
            "total_probability": sum(o.probability for o in outcomes),
            "time_horizon": time_horizon,
            "discount_applied": time_horizon > 0,
        }

        return total_emv, details

    def compute_emv_for_action(
        self,
        action: str,
        context: Optional[dict[str, Any]] = None,
        time_horizon: int = 0,
    ) -> tuple[float, dict[str, Any]]:
        """
        Compute EMV for a registered action.

        Args:
            action: Action name
            context: Context for estimation
            time_horizon: Planning horizon

        Returns:
            Tuple of (emv_value, details_dict)
        """
        outcomes = self._outcome_registry.get(action)

        if outcomes is None:
            return 0.0, {"error": f"unknown_action: {action}"}

        # Update probabilities/values if estimators available
        if self._probability_estimator or self._value_estimator:
            updated_outcomes = []
            for outcome in outcomes:
                prob = outcome.probability
                value = outcome.value

                if self._probability_estimator:
                    prob = self._probability_estimator(outcome.name, context or {})

                if self._value_estimator:
                    value = self._value_estimator(outcome.name, context or {})

                updated_outcomes.append(Outcome(
                    name=outcome.name,
                    value=value,
                    probability=prob,
                    outcome_type=outcome.outcome_type,
                    confidence=outcome.confidence,
                    time_to_realize=outcome.time_to_realize,
                ))
            outcomes = updated_outcomes

        return self.compute_emv(outcomes, context, time_horizon)

    def compare_actions(
        self,
        actions: list[str],
        context: Optional[dict[str, Any]] = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """
        Compare EMV across multiple actions.

        Args:
            actions: List of action names
            context: Shared context

        Returns:
            List of (action, emv, details) sorted by EMV descending
        """
        results = []

        for action in actions:
            emv, details = self.compute_emv_for_action(action, context)
            results.append((action, emv, details))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def compute_value_of_information(
        self,
        action: str,
        uncertain_variable: str,
        possible_values: list[tuple[Any, float]],  # (value, probability) pairs
        context: Optional[dict[str, Any]] = None,
    ) -> float:
        """
        Compute the value of perfect information for a variable.

        Args:
            action: Action being considered
            uncertain_variable: Variable we could learn
            possible_values: Possible values and their probabilities
            context: Current context

        Returns:
            Value of perfect information
        """
        context = context or {}

        # Current EMV without information
        current_emv, _ = self.compute_emv_for_action(action, context)

        # Expected EMV with perfect information
        expected_emv_with_info = 0.0

        for value, prob in possible_values:
            # Context with known value
            informed_context = {**context, uncertain_variable: value}
            informed_emv, _ = self.compute_emv_for_action(action, informed_context)
            expected_emv_with_info += prob * informed_emv

        return expected_emv_with_info - current_emv

    def sensitivity_analysis(
        self,
        action: str,
        variable: str,
        values: list[float],
        context: Optional[dict[str, Any]] = None,
    ) -> list[tuple[float, float]]:
        """
        Perform sensitivity analysis on a variable.

        Args:
            action: Action to analyze
            variable: Variable to vary
            values: Values to test
            context: Base context

        Returns:
            List of (variable_value, emv) pairs
        """
        context = context or {}
        results = []

        for value in values:
            test_context = {**context, variable: value}
            emv, _ = self.compute_emv_for_action(action, test_context)
            results.append((value, emv))

        return results

    def _adjust_probability(
        self,
        prob: float,
        outcome: Outcome,
        context: dict[str, Any],
    ) -> float:
        """Adjust probability based on config and context."""
        # Clip to bounds
        prob = max(self.config.probability_floor, min(self.config.probability_ceiling, prob))

        # Could add context-based adjustments here
        return prob

    def _adjust_value(
        self,
        value: float,
        outcome: Outcome,
        context: dict[str, Any],
    ) -> float:
        """Adjust value based on config and context."""
        # Apply scaling
        value *= self.config.value_scale

        # Could add context-based adjustments here
        return value

    def _compute_discount(self, steps: float) -> float:
        """Compute discount factor for future value."""
        if steps <= 0:
            return 1.0

        if self.config.discount_type == "exponential":
            return self.config.discount_rate ** steps

        elif self.config.discount_type == "hyperbolic":
            # Hyperbolic discounting: 1 / (1 + k*t)
            k = -math.log(self.config.discount_rate)
            return 1.0 / (1.0 + k * steps)

        return self.config.discount_rate ** steps


class DecisionTreeEMV:
    """
    EMV calculator using decision tree representation.

    Useful for sequential decisions with branching outcomes.
    """

    @dataclass
    class Node:
        """Node in decision tree."""
        name: str
        node_type: str  # "decision", "chance", "terminal"
        value: float = 0.0
        probability: float = 1.0
        children: list["DecisionTreeEMV.Node"] = field(default_factory=list)

    def __init__(self, config: Optional[EMVConfig] = None):
        self.config = config or EMVConfig()
        self._root: Optional[DecisionTreeEMV.Node] = None

    def set_tree(self, root: Node) -> None:
        """Set the decision tree."""
        self._root = root

    def compute_emv(self) -> tuple[float, str]:
        """
        Compute EMV and optimal decision path.

        Returns:
            Tuple of (emv, optimal_path_description)
        """
        if self._root is None:
            return 0.0, "no_tree"

        emv, path = self._evaluate_node(self._root)
        return emv, " -> ".join(path)

    def _evaluate_node(self, node: Node) -> tuple[float, list[str]]:
        """Recursively evaluate a node."""
        if node.node_type == "terminal":
            return node.value * node.probability, [node.name]

        if not node.children:
            return node.value * node.probability, [node.name]

        if node.node_type == "decision":
            # Take maximum EMV choice
            best_emv = float("-inf")
            best_path = []

            for child in node.children:
                child_emv, child_path = self._evaluate_node(child)
                if child_emv > best_emv:
                    best_emv = child_emv
                    best_path = child_path

            return best_emv * node.probability, [node.name] + best_path

        elif node.node_type == "chance":
            # Expected value across all branches
            total_emv = 0.0
            paths = []

            for child in node.children:
                child_emv, child_path = self._evaluate_node(child)
                total_emv += child_emv
                paths.append(child_path)

            # Return weighted path (simplified - just show first)
            return total_emv * node.probability, [node.name] + (paths[0] if paths else [])

        return 0.0, [node.name]
