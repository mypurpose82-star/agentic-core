"""
Failure Analysis Module - Post-decision diagnostics

Prevents repeating mistakes through:
- Expected vs realized EMV comparison
- Root cause analysis
- Memory reinforcement
- Policy penalties
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import math


class FailureType(Enum):
    """Categories of failure."""
    PREDICTION_ERROR = "prediction_error"  # Expected != Actual
    CONSTRAINT_VIOLATION = "constraint_violation"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    EXTERNAL_FAILURE = "external_failure"
    POLICY_ERROR = "policy_error"  # Wrong action selected
    MODEL_ERROR = "model_error"  # Environment model was wrong
    UNKNOWN = "unknown"


class FailureSeverity(Enum):
    """Severity of failure."""
    LOW = "low"  # Minor deviation, easily recoverable
    MEDIUM = "medium"  # Significant deviation, recovery possible
    HIGH = "high"  # Major failure, significant impact
    CRITICAL = "critical"  # Severe failure, requires intervention


@dataclass
class FailureReport:
    """Detailed report of a failure."""

    failure_id: str
    failure_type: FailureType
    severity: FailureSeverity
    timestamp: datetime = field(default_factory=datetime.now)

    # Context
    state_at_failure: Any = None
    action_taken: Any = None
    expected_outcome: Any = None
    actual_outcome: Any = None

    # EMV analysis
    expected_emv: float = 0.0
    realized_emv: float = 0.0
    emv_deviation: float = 0.0
    emv_deviation_percent: float = 0.0

    # Root cause analysis
    root_causes: list[str] = field(default_factory=list)
    contributing_factors: list[str] = field(default_factory=list)

    # Recommendations
    policy_adjustments: list[str] = field(default_factory=list)
    memory_reinforcements: list[str] = field(default_factory=list)
    model_corrections: list[str] = field(default_factory=list)

    # Related data
    related_memories: list[str] = field(default_factory=list)
    similar_past_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "failure_id": self.failure_id,
            "failure_type": self.failure_type.value,
            "severity": self.severity.value,
            "timestamp": self.timestamp.isoformat(),
            "expected_emv": self.expected_emv,
            "realized_emv": self.realized_emv,
            "emv_deviation": self.emv_deviation,
            "root_causes": self.root_causes,
            "policy_adjustments": self.policy_adjustments,
        }


@dataclass
class AnalysisConfig:
    """Configuration for failure analysis."""

    # EMV deviation thresholds
    low_deviation_threshold: float = 0.1  # 10%
    medium_deviation_threshold: float = 0.25  # 25%
    high_deviation_threshold: float = 0.5  # 50%

    # Root cause analysis
    max_root_causes: int = 5
    min_cause_confidence: float = 0.3

    # Pattern detection
    pattern_window_size: int = 100
    pattern_threshold: int = 3  # Minimum occurrences to detect pattern

    # Learning adjustments
    penalty_multiplier: float = 1.5
    reinforcement_strength: float = 0.2


class FailureAnalyzer:
    """
    Post-decision diagnostics to prevent repeating mistakes.

    Analyzes failures to identify root causes, reinforce relevant
    memories, and adjust policies to avoid similar failures.
    """

    def __init__(self, config: Optional[AnalysisConfig] = None):
        self.config = config or AnalysisConfig()
        self._failure_history: list[FailureReport] = []
        self._failure_patterns: dict[str, list[FailureReport]] = {}
        self._root_cause_catalog: dict[str, list[str]] = {}

        # Callbacks for applying learnings
        self._memory_reinforcer: Optional[Callable[[list[str], float], None]] = None
        self._policy_adjuster: Optional[Callable[[str, float], None]] = None
        self._model_corrector: Optional[Callable[[str, Any], None]] = None

    def set_memory_reinforcer(
        self,
        reinforcer: Callable[[list[str], float], None],
    ) -> None:
        """Set callback for reinforcing memories."""
        self._memory_reinforcer = reinforcer

    def set_policy_adjuster(
        self,
        adjuster: Callable[[str, float], None],
    ) -> None:
        """Set callback for adjusting policy."""
        self._policy_adjuster = adjuster

    def set_model_corrector(
        self,
        corrector: Callable[[str, Any], None],
    ) -> None:
        """Set callback for correcting environment model."""
        self._model_corrector = corrector

    def analyze(
        self,
        state: Any,
        action: Any,
        expected_emv: float,
        realized_emv: float,
        expected_outcome: Any,
        actual_outcome: Any,
        context: Optional[dict[str, Any]] = None,
    ) -> Optional[FailureReport]:
        """
        Analyze a decision outcome for failures.

        Args:
            state: State at decision time
            action: Action taken
            expected_emv: Expected EMV before action
            realized_emv: Actual EMV realized
            expected_outcome: What we expected to happen
            actual_outcome: What actually happened
            context: Additional context

        Returns:
            FailureReport if failure detected, None otherwise
        """
        context = context or {}

        # Calculate deviation
        emv_deviation = realized_emv - expected_emv
        if abs(expected_emv) > 0.001:
            deviation_percent = abs(emv_deviation / expected_emv)
        else:
            deviation_percent = abs(emv_deviation)

        # Determine if this is a failure
        severity = self._determine_severity(deviation_percent, context)

        if severity is None:
            return None  # Not a failure

        # Generate failure ID
        failure_id = f"failure_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self._failure_history)}"

        # Determine failure type
        failure_type = self._classify_failure_type(
            state, action, expected_outcome, actual_outcome, context
        )

        # Perform root cause analysis
        root_causes, contributing_factors = self._analyze_root_causes(
            state, action, expected_outcome, actual_outcome, context
        )

        # Generate recommendations
        policy_adjustments = self._generate_policy_adjustments(
            failure_type, root_causes, action
        )
        memory_reinforcements = self._identify_memory_reinforcements(
            failure_type, root_causes, context
        )
        model_corrections = self._identify_model_corrections(
            failure_type, expected_outcome, actual_outcome
        )

        # Find similar past failures
        similar_failures = self._find_similar_failures(
            failure_type, root_causes
        )

        # Create report
        report = FailureReport(
            failure_id=failure_id,
            failure_type=failure_type,
            severity=severity,
            state_at_failure=state,
            action_taken=action,
            expected_outcome=expected_outcome,
            actual_outcome=actual_outcome,
            expected_emv=expected_emv,
            realized_emv=realized_emv,
            emv_deviation=emv_deviation,
            emv_deviation_percent=deviation_percent,
            root_causes=root_causes,
            contributing_factors=contributing_factors,
            policy_adjustments=policy_adjustments,
            memory_reinforcements=memory_reinforcements,
            model_corrections=model_corrections,
            similar_past_failures=similar_failures,
        )

        # Record failure
        self._failure_history.append(report)
        self._update_patterns(report)

        # Apply learnings
        self._apply_learnings(report)

        return report

    def _determine_severity(
        self,
        deviation_percent: float,
        context: dict[str, Any],
    ) -> Optional[FailureSeverity]:
        """Determine failure severity based on deviation."""
        # Check for constraint violations (always at least medium)
        if context.get("constraint_violated"):
            if context.get("hard_constraint"):
                return FailureSeverity.CRITICAL
            return FailureSeverity.MEDIUM

        # Based on EMV deviation
        if deviation_percent >= self.config.high_deviation_threshold:
            return FailureSeverity.HIGH
        elif deviation_percent >= self.config.medium_deviation_threshold:
            return FailureSeverity.MEDIUM
        elif deviation_percent >= self.config.low_deviation_threshold:
            return FailureSeverity.LOW

        return None  # Not a failure

    def _classify_failure_type(
        self,
        state: Any,
        action: Any,
        expected_outcome: Any,
        actual_outcome: Any,
        context: dict[str, Any],
    ) -> FailureType:
        """Classify the type of failure."""
        if context.get("constraint_violated"):
            return FailureType.CONSTRAINT_VIOLATION

        if context.get("timeout"):
            return FailureType.TIMEOUT

        if context.get("resource_exhausted"):
            return FailureType.RESOURCE_EXHAUSTION

        if context.get("external_error"):
            return FailureType.EXTERNAL_FAILURE

        if context.get("environment_mismatch"):
            return FailureType.MODEL_ERROR

        if context.get("action_inappropriate"):
            return FailureType.POLICY_ERROR

        # Default to prediction error
        return FailureType.PREDICTION_ERROR

    def _analyze_root_causes(
        self,
        state: Any,
        action: Any,
        expected_outcome: Any,
        actual_outcome: Any,
        context: dict[str, Any],
    ) -> tuple[list[str], list[str]]:
        """Analyze root causes of failure."""
        root_causes = []
        contributing_factors = []

        # Check for known patterns
        if context.get("high_uncertainty"):
            root_causes.append("Decision made under high uncertainty")

        if context.get("novel_state"):
            root_causes.append("Encountered novel/unseen state")

        if context.get("stale_information"):
            contributing_factors.append("Used stale information in decision")

        if context.get("low_confidence_prediction"):
            root_causes.append("Low confidence in outcome prediction")

        if context.get("missing_memory"):
            contributing_factors.append("Relevant memory not retrieved")

        if context.get("environment_changed"):
            root_causes.append("Environment changed unexpectedly")

        # Compare expected vs actual for clues
        if expected_outcome != actual_outcome:
            if isinstance(expected_outcome, dict) and isinstance(actual_outcome, dict):
                for key in expected_outcome:
                    if key in actual_outcome and expected_outcome[key] != actual_outcome[key]:
                        contributing_factors.append(f"Mismatch in {key}: expected {expected_outcome[key]}, got {actual_outcome[key]}")

        # Limit to configured max
        return (
            root_causes[:self.config.max_root_causes],
            contributing_factors[:self.config.max_root_causes],
        )

    def _generate_policy_adjustments(
        self,
        failure_type: FailureType,
        root_causes: list[str],
        action: Any,
    ) -> list[str]:
        """Generate policy adjustment recommendations."""
        adjustments = []

        if failure_type == FailureType.PREDICTION_ERROR:
            adjustments.append(f"Reduce confidence in predictions for action: {action}")
            adjustments.append("Increase exploration in similar states")

        if failure_type == FailureType.CONSTRAINT_VIOLATION:
            adjustments.append(f"Add hard constraint check before action: {action}")
            adjustments.append("Increase constraint awareness in policy")

        if failure_type == FailureType.MODEL_ERROR:
            adjustments.append("Update environment model with observed data")
            adjustments.append("Increase model uncertainty estimates")

        if "high uncertainty" in str(root_causes).lower():
            adjustments.append("Require higher confidence before committing to action")

        if "novel" in str(root_causes).lower():
            adjustments.append("Flag similar states for careful evaluation")

        return adjustments

    def _identify_memory_reinforcements(
        self,
        failure_type: FailureType,
        root_causes: list[str],
        context: dict[str, Any],
    ) -> list[str]:
        """Identify memories that should be reinforced."""
        reinforcements = []

        # Reinforce constraint memories
        if failure_type == FailureType.CONSTRAINT_VIOLATION:
            reinforcements.append("constraint_memories")

        # Reinforce failure case memories
        reinforcements.append("similar_failure_memories")

        # Reinforce environment model memories if model was wrong
        if failure_type == FailureType.MODEL_ERROR:
            reinforcements.append("environment_model_memories")

        return reinforcements

    def _identify_model_corrections(
        self,
        failure_type: FailureType,
        expected_outcome: Any,
        actual_outcome: Any,
    ) -> list[str]:
        """Identify model corrections needed."""
        corrections = []

        if failure_type == FailureType.MODEL_ERROR:
            corrections.append(f"Update transition model: expected {expected_outcome}, observed {actual_outcome}")

        if failure_type == FailureType.PREDICTION_ERROR:
            corrections.append("Recalibrate outcome probability estimates")

        return corrections

    def _find_similar_failures(
        self,
        failure_type: FailureType,
        root_causes: list[str],
    ) -> list[str]:
        """Find similar past failures."""
        similar = []

        for past_failure in self._failure_history[-self.config.pattern_window_size:]:
            if past_failure.failure_type == failure_type:
                # Check root cause overlap
                common_causes = set(root_causes) & set(past_failure.root_causes)
                if common_causes:
                    similar.append(past_failure.failure_id)

        return similar[:5]  # Limit results

    def _update_patterns(self, report: FailureReport) -> None:
        """Update failure patterns."""
        pattern_key = f"{report.failure_type.value}:{','.join(sorted(report.root_causes[:2]))}"

        if pattern_key not in self._failure_patterns:
            self._failure_patterns[pattern_key] = []

        self._failure_patterns[pattern_key].append(report)

    def _apply_learnings(self, report: FailureReport) -> None:
        """Apply learnings from failure analysis."""
        # Reinforce memories
        if self._memory_reinforcer and report.memory_reinforcements:
            strength = self.config.reinforcement_strength * (
                1.5 if report.severity == FailureSeverity.HIGH else 1.0
            )
            self._memory_reinforcer(report.memory_reinforcements, strength)

        # Adjust policy
        if self._policy_adjuster and report.policy_adjustments:
            penalty = self.config.penalty_multiplier * (
                2.0 if report.severity == FailureSeverity.CRITICAL else 1.0
            )
            for adjustment in report.policy_adjustments:
                self._policy_adjuster(adjustment, penalty)

        # Correct models
        if self._model_corrector and report.model_corrections:
            for correction in report.model_corrections:
                self._model_corrector(correction, report.actual_outcome)

    def get_failure_statistics(self) -> dict[str, Any]:
        """Get failure statistics."""
        recent = self._failure_history[-100:]

        type_counts = {}
        severity_counts = {}

        for failure in recent:
            type_counts[failure.failure_type.value] = type_counts.get(failure.failure_type.value, 0) + 1
            severity_counts[failure.severity.value] = severity_counts.get(failure.severity.value, 0) + 1

        # Detect recurring patterns
        recurring_patterns = [
            pattern for pattern, failures in self._failure_patterns.items()
            if len(failures) >= self.config.pattern_threshold
        ]

        return {
            "total_failures": len(self._failure_history),
            "recent_failures": len(recent),
            "by_type": type_counts,
            "by_severity": severity_counts,
            "recurring_patterns": recurring_patterns,
            "average_emv_deviation": (
                sum(f.emv_deviation for f in recent) / len(recent)
                if recent else 0.0
            ),
        }

    def get_improvement_recommendations(self) -> list[str]:
        """Get overall improvement recommendations based on failure patterns."""
        recommendations = []

        stats = self.get_failure_statistics()

        # Check for dominant failure types
        if stats["by_type"]:
            dominant_type = max(stats["by_type"], key=stats["by_type"].get)
            if stats["by_type"][dominant_type] > len(self._failure_history[-100:]) * 0.3:
                recommendations.append(f"Focus on reducing {dominant_type} failures")

        # Check for recurring patterns
        if stats["recurring_patterns"]:
            recommendations.append(f"Address recurring patterns: {stats['recurring_patterns'][:3]}")

        # High severity check
        if stats["by_severity"].get("critical", 0) > 0:
            recommendations.append("Implement additional safeguards for critical failure prevention")

        return recommendations
