"""
Utility Function - Adjusts EMV for preferences and risk

Advanced agents do not optimize raw EMV. This module provides:
- Risk aversion modeling
- Loss penalties
- Tail-risk weighting
- Non-linear utility curves
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional
import math


class RiskAttitude(Enum):
    """Risk attitude type."""
    RISK_SEEKING = "risk_seeking"
    RISK_NEUTRAL = "risk_neutral"
    RISK_AVERSE = "risk_averse"
    LOSS_AVERSE = "loss_averse"


class UtilityType(Enum):
    """Type of utility function."""
    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    LOGARITHMIC = "logarithmic"
    POWER = "power"
    PROSPECT = "prospect"  # Kahneman-Tversky prospect theory
    QUADRATIC = "quadratic"


@dataclass
class UtilityConfig:
    """Configuration for utility function."""

    utility_type: UtilityType = UtilityType.EXPONENTIAL
    risk_attitude: RiskAttitude = RiskAttitude.RISK_AVERSE

    # Risk aversion parameter
    # Higher = more risk averse (for exponential: r > 0 is risk averse)
    risk_aversion: float = 0.1

    # Loss aversion (for prospect theory)
    # Lambda > 1 means losses hurt more than equivalent gains
    loss_aversion: float = 2.25

    # Reference point for prospect theory
    reference_point: float = 0.0

    # Power parameter (for power utility)
    power_alpha: float = 0.88

    # Tail risk parameters
    weight_tail_risk: bool = True
    tail_percentile: float = 0.05  # 5% worst outcomes
    tail_weight_multiplier: float = 2.0

    # Bounds
    min_utility: float = -1000.0
    max_utility: float = 1000.0


class UtilityFunction(ABC):
    """Abstract base for utility functions."""

    @abstractmethod
    def utility(self, value: float) -> float:
        """Convert value to utility."""
        pass

    @abstractmethod
    def inverse_utility(self, utility: float) -> float:
        """Convert utility back to value (certainty equivalent)."""
        pass


class LinearUtility(UtilityFunction):
    """Linear (risk-neutral) utility."""

    def utility(self, value: float) -> float:
        return value

    def inverse_utility(self, utility: float) -> float:
        return utility


class ExponentialUtility(UtilityFunction):
    """
    Exponential utility function: U(x) = -exp(-r*x) / r

    Exhibits constant absolute risk aversion (CARA).
    """

    def __init__(self, risk_aversion: float = 0.1):
        self.r = risk_aversion

    def utility(self, value: float) -> float:
        if self.r == 0:
            return value
        # Avoid overflow
        exp_arg = min(700, max(-700, -self.r * value))
        return -math.exp(exp_arg) / self.r

    def inverse_utility(self, utility: float) -> float:
        if self.r == 0:
            return utility
        return -math.log(-self.r * utility) / self.r


class LogarithmicUtility(UtilityFunction):
    """
    Logarithmic utility: U(x) = ln(x) for x > 0

    Exhibits constant relative risk aversion (CRRA) with coefficient 1.
    """

    def __init__(self, shift: float = 1.0):
        """
        Args:
            shift: Added to value to handle negative/zero values
        """
        self.shift = shift

    def utility(self, value: float) -> float:
        shifted = value + self.shift
        if shifted <= 0:
            return float("-inf")
        return math.log(shifted)

    def inverse_utility(self, utility: float) -> float:
        return math.exp(utility) - self.shift


class PowerUtility(UtilityFunction):
    """
    Power utility: U(x) = x^alpha / alpha for alpha != 0

    Also known as CRRA utility. alpha < 1 is risk averse.
    """

    def __init__(self, alpha: float = 0.88):
        self.alpha = alpha

    def utility(self, value: float) -> float:
        if self.alpha == 0:
            return math.log(value) if value > 0 else float("-inf")

        if value < 0:
            # Handle negative values with sign-preserving power
            return -abs(value) ** self.alpha / self.alpha

        return value ** self.alpha / self.alpha

    def inverse_utility(self, utility: float) -> float:
        if self.alpha == 0:
            return math.exp(utility)

        if utility < 0:
            return -(abs(utility * self.alpha) ** (1 / self.alpha))

        return (utility * self.alpha) ** (1 / self.alpha)


class ProspectUtility(UtilityFunction):
    """
    Prospect theory utility function (Kahneman & Tversky).

    Features:
    - Loss aversion: losses hurt more than equivalent gains
    - Diminishing sensitivity: value function is concave for gains, convex for losses
    - Reference dependence: utility is relative to reference point
    """

    def __init__(
        self,
        alpha: float = 0.88,  # Diminishing sensitivity for gains
        beta: float = 0.88,  # Diminishing sensitivity for losses
        lambda_: float = 2.25,  # Loss aversion coefficient
        reference: float = 0.0,
    ):
        self.alpha = alpha
        self.beta = beta
        self.lambda_ = lambda_
        self.reference = reference

    def utility(self, value: float) -> float:
        x = value - self.reference

        if x >= 0:
            # Gain domain
            return x ** self.alpha
        else:
            # Loss domain (with loss aversion)
            return -self.lambda_ * (abs(x) ** self.beta)

    def inverse_utility(self, utility: float) -> float:
        if utility >= 0:
            return utility ** (1 / self.alpha) + self.reference
        else:
            return -(abs(utility) / self.lambda_) ** (1 / self.beta) + self.reference

    def probability_weight(self, p: float, is_gain: bool = True) -> float:
        """
        Apply probability weighting (overweight small probs, underweight large).

        Uses Prelec's probability weighting function.
        """
        if p <= 0:
            return 0.0
        if p >= 1:
            return 1.0

        # Prelec weighting function
        gamma = 0.61 if is_gain else 0.69
        return math.exp(-((-math.log(p)) ** gamma))


class CompositeUtility:
    """
    Composite utility function with full configuration support.

    Combines multiple utility concepts into a single framework.
    """

    def __init__(self, config: Optional[UtilityConfig] = None):
        self.config = config or UtilityConfig()
        self._base_utility = self._create_base_utility()

    def _create_base_utility(self) -> UtilityFunction:
        """Create the base utility function from config."""
        if self.config.utility_type == UtilityType.LINEAR:
            return LinearUtility()

        elif self.config.utility_type == UtilityType.EXPONENTIAL:
            return ExponentialUtility(self.config.risk_aversion)

        elif self.config.utility_type == UtilityType.LOGARITHMIC:
            return LogarithmicUtility()

        elif self.config.utility_type == UtilityType.POWER:
            return PowerUtility(self.config.power_alpha)

        elif self.config.utility_type == UtilityType.PROSPECT:
            return ProspectUtility(
                alpha=self.config.power_alpha,
                lambda_=self.config.loss_aversion,
                reference=self.config.reference_point,
            )

        else:
            return LinearUtility()

    def utility(self, value: float) -> float:
        """
        Compute utility of a value.

        Args:
            value: Monetary/economic value

        Returns:
            Utility value
        """
        u = self._base_utility.utility(value)

        # Apply bounds
        return max(self.config.min_utility, min(self.config.max_utility, u))

    def expected_utility(self, outcomes: list[tuple[float, float]]) -> float:
        """
        Compute expected utility of outcomes.

        Args:
            outcomes: List of (value, probability) tuples

        Returns:
            Expected utility
        """
        eu = 0.0

        for value, prob in outcomes:
            u = self.utility(value)
            eu += u * prob

        return eu

    def certainty_equivalent(self, outcomes: list[tuple[float, float]]) -> float:
        """
        Compute certainty equivalent of a lottery.

        The certainty equivalent is the guaranteed amount that gives
        the same utility as the uncertain lottery.

        Args:
            outcomes: List of (value, probability) tuples

        Returns:
            Certainty equivalent value
        """
        eu = self.expected_utility(outcomes)
        return self._base_utility.inverse_utility(eu)

    def risk_premium(self, outcomes: list[tuple[float, float]]) -> float:
        """
        Compute risk premium.

        Risk premium = Expected Value - Certainty Equivalent

        Positive risk premium means agent would pay to avoid uncertainty.

        Args:
            outcomes: List of (value, probability) tuples

        Returns:
            Risk premium
        """
        ev = sum(v * p for v, p in outcomes)
        ce = self.certainty_equivalent(outcomes)
        return ev - ce

    def compute_utility_with_tail_risk(
        self,
        outcomes: list[tuple[float, float]],
    ) -> float:
        """
        Compute expected utility with extra weight on tail risk.

        Args:
            outcomes: List of (value, probability) tuples

        Returns:
            Tail-risk-adjusted expected utility
        """
        if not self.config.weight_tail_risk:
            return self.expected_utility(outcomes)

        # Sort outcomes by value
        sorted_outcomes = sorted(outcomes, key=lambda x: x[0])

        # Identify tail outcomes
        cumulative_prob = 0.0
        tail_outcomes = []
        normal_outcomes = []

        for value, prob in sorted_outcomes:
            cumulative_prob += prob
            if cumulative_prob <= self.config.tail_percentile:
                tail_outcomes.append((value, prob))
            else:
                normal_outcomes.append((value, prob))

        # Compute utility with tail weighting
        tail_eu = sum(
            self.utility(v) * p * self.config.tail_weight_multiplier
            for v, p in tail_outcomes
        )

        normal_eu = sum(
            self.utility(v) * p
            for v, p in normal_outcomes
        )

        # Renormalize
        total_weight = (
            sum(p * self.config.tail_weight_multiplier for _, p in tail_outcomes) +
            sum(p for _, p in normal_outcomes)
        )

        if total_weight > 0:
            return (tail_eu + normal_eu) / total_weight

        return 0.0

    def utility_adjusted_emv(
        self,
        emv: float,
        variance: float,
    ) -> float:
        """
        Adjust EMV based on variance (mean-variance utility).

        U = EMV - (risk_aversion/2) * Variance

        Args:
            emv: Expected monetary value
            variance: Variance of outcomes

        Returns:
            Risk-adjusted value
        """
        return emv - (self.config.risk_aversion / 2) * variance


class MultiAttributeUtility:
    """
    Multi-attribute utility function for decisions with multiple objectives.
    """

    def __init__(self):
        self._attributes: dict[str, UtilityFunction] = {}
        self._weights: dict[str, float] = {}

    def add_attribute(
        self,
        name: str,
        utility_fn: UtilityFunction,
        weight: float = 1.0,
    ) -> None:
        """Add an attribute with its utility function."""
        self._attributes[name] = utility_fn
        self._weights[name] = weight

    def utility(self, values: dict[str, float]) -> float:
        """
        Compute multi-attribute utility.

        Args:
            values: Dictionary mapping attribute names to values

        Returns:
            Combined utility
        """
        total_utility = 0.0
        total_weight = sum(self._weights.values())

        for name, utility_fn in self._attributes.items():
            value = values.get(name, 0.0)
            weight = self._weights.get(name, 1.0) / total_weight
            total_utility += weight * utility_fn.utility(value)

        return total_utility

    def tradeoff_rate(
        self,
        attr1: str,
        attr2: str,
        values: dict[str, float],
        delta: float = 0.01,
    ) -> float:
        """
        Compute marginal rate of substitution between attributes.

        Returns how much attr2 must increase to compensate for
        a unit decrease in attr1.
        """
        if attr1 not in self._attributes or attr2 not in self._attributes:
            return 0.0

        # Compute marginal utilities
        u1_fn = self._attributes[attr1]
        u2_fn = self._attributes[attr2]
        w1 = self._weights.get(attr1, 1.0)
        w2 = self._weights.get(attr2, 1.0)

        v1 = values.get(attr1, 0.0)
        v2 = values.get(attr2, 0.0)

        # Numerical derivative
        mu1 = (u1_fn.utility(v1 + delta) - u1_fn.utility(v1)) / delta * w1
        mu2 = (u2_fn.utility(v2 + delta) - u2_fn.utility(v2)) / delta * w2

        if abs(mu2) < 1e-10:
            return float("inf")

        return mu1 / mu2
