"""
Risk Model - Explicit downside modeling

This module separates value from survivability through:
- CVaR (Conditional Value at Risk)
- Worst-case loss analysis
- Constraint violation probability
- Stress scenarios
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional
import math


class RiskMetric(Enum):
    """Type of risk metric."""
    VAR = "var"  # Value at Risk
    CVAR = "cvar"  # Conditional Value at Risk (Expected Shortfall)
    WORST_CASE = "worst_case"
    SEMI_VARIANCE = "semi_variance"  # Downside variance only
    SORTINO = "sortino"  # Sortino ratio
    MAX_DRAWDOWN = "max_drawdown"


class RiskType(Enum):
    """Category of risk."""
    SAFETY = "safety"
    COMPLIANCE = "compliance"
    OPERATIONAL = "operational"
    REPUTATIONAL = "reputational"
    FINANCIAL = "financial"
    STRATEGIC = "strategic"


@dataclass
class RiskConfig:
    """Configuration for risk modeling."""

    # VaR/CVaR parameters
    confidence_level: float = 0.95  # 95% VaR
    cvar_alpha: float = 0.05  # 5% worst outcomes for CVaR

    # Risk thresholds
    acceptable_risk_threshold: float = 0.3
    high_risk_threshold: float = 0.7
    critical_risk_threshold: float = 0.9

    # Constraint violation
    max_violation_probability: float = 0.01  # 1% max

    # Stress testing
    stress_scenarios_enabled: bool = True
    n_stress_scenarios: int = 10
    stress_severity_multiplier: float = 2.0

    # Risk aggregation
    aggregation_method: str = "weighted_sum"  # weighted_sum, max, sqrt_sum_squares
    risk_type_weights: dict[str, float] = None

    def __post_init__(self):
        if self.risk_type_weights is None:
            self.risk_type_weights = {
                "safety": 2.0,
                "compliance": 1.5,
                "operational": 1.0,
                "reputational": 0.8,
                "financial": 1.0,
                "strategic": 0.7,
            }


@dataclass
class RiskAssessment:
    """Result of risk assessment."""

    overall_risk: float  # 0-1 scale
    risk_level: str  # low, medium, high, critical

    # Component risks
    risk_by_type: dict[str, float] = field(default_factory=dict)

    # Metrics
    var: Optional[float] = None
    cvar: Optional[float] = None
    worst_case: Optional[float] = None
    violation_probability: Optional[float] = None

    # Stress test results
    stress_test_results: list[dict[str, Any]] = field(default_factory=list)

    # Recommendations
    mitigations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "overall_risk": self.overall_risk,
            "risk_level": self.risk_level,
            "risk_by_type": self.risk_by_type,
            "var": self.var,
            "cvar": self.cvar,
            "worst_case": self.worst_case,
            "violation_probability": self.violation_probability,
            "mitigations": self.mitigations,
        }


@dataclass
class Constraint:
    """Definition of a constraint that could be violated."""

    name: str
    constraint_type: str  # hard, soft
    threshold: float
    variable: str  # Variable to check

    # Violation consequences
    violation_severity: float = 1.0  # Multiplier for risk
    violation_cost: float = 0.0  # Direct cost of violation

    # Evaluation function
    evaluate_fn: Optional[Callable[[float], bool]] = None  # Returns True if satisfied


class RiskModel:
    """
    Explicit downside modeling for agent decisions.

    Separates value from survivability by modeling risks independently
    from expected returns.
    """

    def __init__(self, config: Optional[RiskConfig] = None):
        self.config = config or RiskConfig()
        self._constraints: list[Constraint] = []
        self._risk_factors: dict[str, Callable[[dict], float]] = {}
        self._historical_outcomes: list[float] = []

    def add_constraint(self, constraint: Constraint) -> None:
        """Add a constraint to monitor."""
        self._constraints.append(constraint)

    def add_risk_factor(
        self,
        name: str,
        factor_fn: Callable[[dict], float],  # context -> risk (0-1)
    ) -> None:
        """Add a risk factor calculator."""
        self._risk_factors[name] = factor_fn

    def record_outcome(self, outcome: float) -> None:
        """Record an outcome for historical analysis."""
        self._historical_outcomes.append(outcome)
        # Keep bounded history
        if len(self._historical_outcomes) > 1000:
            self._historical_outcomes = self._historical_outcomes[-500:]

    def assess_risk(
        self,
        outcomes: list[tuple[float, float]],  # (value, probability) pairs
        context: Optional[dict[str, Any]] = None,
    ) -> RiskAssessment:
        """
        Perform comprehensive risk assessment.

        Args:
            outcomes: Possible outcomes with probabilities
            context: Current context for risk factor evaluation

        Returns:
            RiskAssessment with all metrics
        """
        context = context or {}

        # Compute core metrics
        var = self.compute_var(outcomes)
        cvar = self.compute_cvar(outcomes)
        worst = self.compute_worst_case(outcomes)

        # Compute constraint violation probability
        violation_prob = self.compute_violation_probability(outcomes, context)

        # Compute risk by type
        risk_by_type = self._compute_risk_by_type(context)

        # Aggregate overall risk
        overall_risk = self._aggregate_risk(
            var=var,
            cvar=cvar,
            violation_prob=violation_prob,
            risk_by_type=risk_by_type,
        )

        # Determine risk level
        risk_level = self._classify_risk_level(overall_risk)

        # Run stress tests if enabled
        stress_results = []
        if self.config.stress_scenarios_enabled:
            stress_results = self._run_stress_tests(outcomes, context)

        # Generate mitigation recommendations
        mitigations = self._generate_mitigations(
            overall_risk,
            risk_by_type,
            violation_prob,
        )

        return RiskAssessment(
            overall_risk=overall_risk,
            risk_level=risk_level,
            risk_by_type=risk_by_type,
            var=var,
            cvar=cvar,
            worst_case=worst,
            violation_probability=violation_prob,
            stress_test_results=stress_results,
            mitigations=mitigations,
        )

    def compute_var(
        self,
        outcomes: list[tuple[float, float]],
        alpha: Optional[float] = None,
    ) -> float:
        """
        Compute Value at Risk.

        VaR is the maximum loss at a given confidence level.

        Args:
            outcomes: (value, probability) pairs
            alpha: Confidence level (default from config)

        Returns:
            VaR value (negative = loss)
        """
        alpha = alpha or self.config.confidence_level

        # Sort by value ascending (worst first)
        sorted_outcomes = sorted(outcomes, key=lambda x: x[0])

        # Find value at alpha percentile
        cumulative_prob = 0.0
        target_prob = 1 - alpha

        for value, prob in sorted_outcomes:
            cumulative_prob += prob
            if cumulative_prob >= target_prob:
                return value

        # If not found, return worst outcome
        return sorted_outcomes[0][0] if sorted_outcomes else 0.0

    def compute_cvar(
        self,
        outcomes: list[tuple[float, float]],
        alpha: Optional[float] = None,
    ) -> float:
        """
        Compute Conditional Value at Risk (Expected Shortfall).

        CVaR is the expected loss given that loss exceeds VaR.
        It's a more coherent risk measure than VaR.

        Args:
            outcomes: (value, probability) pairs
            alpha: Tail probability (default from config)

        Returns:
            CVaR value (negative = loss)
        """
        alpha = alpha or self.config.cvar_alpha

        # Sort by value ascending
        sorted_outcomes = sorted(outcomes, key=lambda x: x[0])

        # Compute expected value of worst alpha outcomes
        cumulative_prob = 0.0
        weighted_sum = 0.0
        tail_prob = 0.0

        for value, prob in sorted_outcomes:
            if cumulative_prob + prob <= alpha:
                weighted_sum += value * prob
                tail_prob += prob
                cumulative_prob += prob
            elif cumulative_prob < alpha:
                # Partial inclusion
                remaining = alpha - cumulative_prob
                weighted_sum += value * remaining
                tail_prob += remaining
                break
            else:
                break

        if tail_prob > 0:
            return weighted_sum / tail_prob

        return sorted_outcomes[0][0] if sorted_outcomes else 0.0

    def compute_worst_case(
        self,
        outcomes: list[tuple[float, float]],
        min_probability: float = 0.001,
    ) -> float:
        """
        Compute worst-case outcome (with minimum probability).

        Args:
            outcomes: (value, probability) pairs
            min_probability: Minimum probability to consider

        Returns:
            Worst-case value
        """
        relevant_outcomes = [
            (v, p) for v, p in outcomes
            if p >= min_probability
        ]

        if not relevant_outcomes:
            return 0.0

        return min(v for v, _ in relevant_outcomes)

    def compute_violation_probability(
        self,
        outcomes: list[tuple[float, float]],
        context: dict[str, Any],
    ) -> float:
        """
        Compute probability of constraint violation.

        Args:
            outcomes: (value, probability) pairs
            context: Current context with variable values

        Returns:
            Total violation probability
        """
        if not self._constraints:
            return 0.0

        max_violation_prob = 0.0

        for constraint in self._constraints:
            # Get variable value from context
            var_value = context.get(constraint.variable)
            if var_value is None:
                continue

            # Check violation
            violated = False
            if constraint.evaluate_fn:
                violated = not constraint.evaluate_fn(var_value)
            else:
                # Simple threshold check
                violated = var_value > constraint.threshold

            if violated:
                # Hard constraints have probability 1 when violated
                if constraint.constraint_type == "hard":
                    max_violation_prob = max(
                        max_violation_prob,
                        constraint.violation_severity,
                    )
                else:
                    # Soft constraints contribute proportionally
                    if constraint.threshold != 0:
                        violation_ratio = abs(var_value - constraint.threshold) / abs(constraint.threshold)
                        max_violation_prob = max(
                            max_violation_prob,
                            min(1.0, violation_ratio * constraint.violation_severity),
                        )

        return max_violation_prob

    def compute_semi_variance(
        self,
        outcomes: list[tuple[float, float]],
        target: float = 0.0,
    ) -> float:
        """
        Compute semi-variance (downside variance only).

        Only considers deviations below target.

        Args:
            outcomes: (value, probability) pairs
            target: Target value (deviations below this count)

        Returns:
            Semi-variance
        """
        semi_var = 0.0

        for value, prob in outcomes:
            if value < target:
                semi_var += prob * (value - target) ** 2

        return semi_var

    def compute_sortino_ratio(
        self,
        outcomes: list[tuple[float, float]],
        risk_free_rate: float = 0.0,
    ) -> float:
        """
        Compute Sortino ratio (return per unit of downside risk).

        Args:
            outcomes: (value, probability) pairs
            risk_free_rate: Risk-free return

        Returns:
            Sortino ratio
        """
        expected_return = sum(v * p for v, p in outcomes)
        semi_var = self.compute_semi_variance(outcomes, risk_free_rate)

        if semi_var <= 0:
            return float("inf") if expected_return > risk_free_rate else 0.0

        downside_std = math.sqrt(semi_var)
        return (expected_return - risk_free_rate) / downside_std

    def _compute_risk_by_type(self, context: dict[str, Any]) -> dict[str, float]:
        """Compute risk levels by risk type."""
        risk_by_type = {}

        for factor_name, factor_fn in self._risk_factors.items():
            try:
                risk_value = factor_fn(context)
                risk_by_type[factor_name] = min(1.0, max(0.0, risk_value))
            except Exception:
                risk_by_type[factor_name] = 0.5  # Default to medium risk

        return risk_by_type

    def _aggregate_risk(
        self,
        var: float,
        cvar: float,
        violation_prob: float,
        risk_by_type: dict[str, float],
    ) -> float:
        """Aggregate multiple risk metrics into overall risk."""
        # Normalize financial risk metrics
        # Assuming values are in some reasonable range
        normalized_var = min(1.0, max(0.0, -var / 100)) if var < 0 else 0.0
        normalized_cvar = min(1.0, max(0.0, -cvar / 100)) if cvar < 0 else 0.0

        components = {
            "var": normalized_var * 0.15,
            "cvar": normalized_cvar * 0.25,
            "violation": violation_prob * 0.30,
        }

        # Add risk by type with weights
        for risk_type, risk_value in risk_by_type.items():
            weight = self.config.risk_type_weights.get(risk_type, 1.0)
            components[risk_type] = risk_value * weight * 0.3 / len(risk_by_type) if risk_by_type else 0.0

        # Aggregate based on method
        if self.config.aggregation_method == "max":
            return max(components.values()) if components else 0.0

        elif self.config.aggregation_method == "sqrt_sum_squares":
            return min(1.0, math.sqrt(sum(v ** 2 for v in components.values())))

        else:  # weighted_sum
            return min(1.0, sum(components.values()))

    def _classify_risk_level(self, risk: float) -> str:
        """Classify risk into level category."""
        if risk >= self.config.critical_risk_threshold:
            return "critical"
        elif risk >= self.config.high_risk_threshold:
            return "high"
        elif risk >= self.config.acceptable_risk_threshold:
            return "medium"
        else:
            return "low"

    def _run_stress_tests(
        self,
        outcomes: list[tuple[float, float]],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Run stress test scenarios."""
        results = []

        for i in range(self.config.n_stress_scenarios):
            # Create stressed outcomes
            stressed_outcomes = [
                (v * self.config.stress_severity_multiplier if v < 0 else v, p)
                for v, p in outcomes
            ]

            stressed_cvar = self.compute_cvar(stressed_outcomes)

            results.append({
                "scenario_id": i,
                "severity": self.config.stress_severity_multiplier,
                "cvar": stressed_cvar,
                "worst_case": self.compute_worst_case(stressed_outcomes),
            })

        return results

    def _generate_mitigations(
        self,
        overall_risk: float,
        risk_by_type: dict[str, float],
        violation_prob: float,
    ) -> list[str]:
        """Generate risk mitigation recommendations."""
        mitigations = []

        if overall_risk >= self.config.high_risk_threshold:
            mitigations.append("Consider escalating to human oversight")
            mitigations.append("Explore alternative lower-risk actions")

        if violation_prob > self.config.max_violation_probability:
            mitigations.append("Action may violate constraints - review constraints")

        # Type-specific mitigations
        for risk_type, risk_value in risk_by_type.items():
            if risk_value > self.config.acceptable_risk_threshold:
                mitigations.append(f"Address {risk_type} risk factors")

        return mitigations
