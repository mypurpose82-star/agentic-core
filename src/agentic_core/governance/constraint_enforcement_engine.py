"""
Constraint Enforcement Engine - Hard stop mechanism

Ensures:
- No forbidden actions
- No policy overrides
- Deterministic enforcement

CONSTRAINTS ARE NOT SUGGESTIONS.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import json
import os


class ConstraintType(Enum):
    """Type of constraint."""
    HARD = "hard"  # Must never be violated
    SOFT = "soft"  # Should not be violated, but can be with penalty
    ADVISORY = "advisory"  # Recommendation only


class EnforcementAction(Enum):
    """Action to take on constraint violation."""
    BLOCK = "block"  # Block the action
    HALT = "halt"  # Halt the agent
    WARN = "warn"  # Log warning but allow
    PENALIZE = "penalize"  # Apply penalty but allow
    ESCALATE = "escalate"  # Escalate to human


@dataclass
class ConstraintDefinition:
    """Definition of a constraint."""

    id: str
    name: str
    description: str
    constraint_type: ConstraintType

    # Evaluation
    condition: Callable[[Any, Any, dict], bool]  # (state, action, context) -> satisfied
    scope: str = "global"  # global, action, state, transition

    # Enforcement
    enforcement_action: EnforcementAction = EnforcementAction.BLOCK
    penalty: float = 0.0  # For soft constraints

    # Metadata
    priority: int = 0  # Higher = checked first
    is_immutable: bool = False  # Cannot be modified or disabled
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class ConstraintViolation:
    """Record of a constraint violation."""

    constraint_id: str
    constraint_name: str
    violation_time: datetime
    state: Any
    action: Any
    context: dict[str, Any]
    enforcement_taken: EnforcementAction
    severity: str  # low, medium, high, critical

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "constraint_id": self.constraint_id,
            "constraint_name": self.constraint_name,
            "violation_time": self.violation_time.isoformat(),
            "enforcement_taken": self.enforcement_taken.value,
            "severity": self.severity,
            "action": str(self.action),
        }


@dataclass
class ConstraintConfig:
    """Configuration for constraint enforcement."""

    # Enforcement mode
    strict_mode: bool = True  # If True, any hard constraint violation halts agent
    allow_soft_violations: bool = True

    # Logging
    log_all_checks: bool = False
    log_violations: bool = True
    log_file: Optional[str] = None

    # Escalation
    escalation_threshold: int = 3  # Violations before escalation
    escalation_callback: Optional[Callable[[ConstraintViolation], None]] = None

    # Recovery
    max_violation_attempts: int = 3
    violation_cooldown_steps: int = 10


class DecisionTrace:
    """Full audit trail for a decision."""

    def __init__(self, decision_id: str):
        self.decision_id = decision_id
        self.timestamp = datetime.now()
        self.entries: list[dict[str, Any]] = []

    def log_state(self, state: Any) -> None:
        """Log environment state."""
        self.entries.append({
            "type": "state",
            "timestamp": datetime.now().isoformat(),
            "data": self._serialize(state),
        })

    def log_memories(self, memories: list[Any]) -> None:
        """Log retrieved memories."""
        self.entries.append({
            "type": "memories",
            "timestamp": datetime.now().isoformat(),
            "count": len(memories),
            "memory_ids": [getattr(m, 'id', str(i)) for i, m in enumerate(memories)],
        })

    def log_emv(self, emv: float, components: dict[str, float]) -> None:
        """Log EMV calculation."""
        self.entries.append({
            "type": "emv",
            "timestamp": datetime.now().isoformat(),
            "emv": emv,
            "components": components,
        })

    def log_action(self, action: Any, metadata: dict[str, Any]) -> None:
        """Log selected action."""
        self.entries.append({
            "type": "action",
            "timestamp": datetime.now().isoformat(),
            "action": self._serialize(action),
            "metadata": metadata,
        })

    def log_constraint_check(self, constraint_id: str, satisfied: bool) -> None:
        """Log constraint check."""
        self.entries.append({
            "type": "constraint_check",
            "timestamp": datetime.now().isoformat(),
            "constraint_id": constraint_id,
            "satisfied": satisfied,
        })

    def log_outcome(self, outcome: Any, reward: float) -> None:
        """Log decision outcome."""
        self.entries.append({
            "type": "outcome",
            "timestamp": datetime.now().isoformat(),
            "outcome": self._serialize(outcome),
            "reward": reward,
        })

    def _serialize(self, obj: Any) -> Any:
        """Serialize object for logging."""
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        if isinstance(obj, (list, tuple)):
            return [self._serialize(item) for item in obj]
        if isinstance(obj, dict):
            return {str(k): self._serialize(v) for k, v in obj.items()}
        return str(obj)

    def to_jsonl(self) -> str:
        """Convert to JSONL format."""
        lines = []
        for entry in self.entries:
            lines.append(json.dumps(entry))
        return "\n".join(lines)


class AuditLogger:
    """Logger for decision audit trails."""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self._current_trace: Optional[DecisionTrace] = None

    def start_decision(self, decision_id: str) -> DecisionTrace:
        """Start a new decision trace."""
        self._current_trace = DecisionTrace(decision_id)
        return self._current_trace

    def end_decision(self) -> None:
        """End current decision and write to log."""
        if self._current_trace is None:
            return

        log_file = os.path.join(
            self.log_dir,
            f"decision_trace_{self._current_trace.timestamp.strftime('%Y%m%d')}.jsonl"
        )

        with open(log_file, "a") as f:
            # Write decision header
            header = {
                "type": "decision_start",
                "decision_id": self._current_trace.decision_id,
                "timestamp": self._current_trace.timestamp.isoformat(),
            }
            f.write(json.dumps(header) + "\n")

            # Write all entries
            f.write(self._current_trace.to_jsonl() + "\n")

            # Write decision footer
            footer = {
                "type": "decision_end",
                "decision_id": self._current_trace.decision_id,
                "entry_count": len(self._current_trace.entries),
            }
            f.write(json.dumps(footer) + "\n")

        self._current_trace = None

    @property
    def current_trace(self) -> Optional[DecisionTrace]:
        """Get current decision trace."""
        return self._current_trace


class ConstraintEngine:
    """
    Hard stop mechanism for constraint enforcement.

    Ensures no forbidden actions, no policy overrides,
    and deterministic enforcement. Constraints are NOT suggestions.
    """

    def __init__(self, config: Optional[ConstraintConfig] = None):
        self.config = config or ConstraintConfig()
        self._constraints: dict[str, ConstraintDefinition] = {}
        self._violations: list[ConstraintViolation] = []
        self._violation_counts: dict[str, int] = {}
        self._audit_logger = AuditLogger(self.config.log_file or "logs")
        self._is_halted = False

    def register_constraint(self, constraint: ConstraintDefinition) -> None:
        """Register a constraint."""
        self._constraints[constraint.id] = constraint

    def remove_constraint(self, constraint_id: str) -> bool:
        """
        Remove a constraint (if mutable).

        Returns:
            True if removed, False if immutable or not found
        """
        constraint = self._constraints.get(constraint_id)
        if constraint is None:
            return False
        if constraint.is_immutable:
            return False

        del self._constraints[constraint_id]
        return True

    def check_action(
        self,
        state: Any,
        action: Any,
        context: Optional[dict[str, Any]] = None,
    ) -> tuple[bool, list[ConstraintViolation]]:
        """
        Check if an action violates any constraints.

        Args:
            state: Current state
            action: Proposed action
            context: Additional context

        Returns:
            Tuple of (is_allowed, violations)
        """
        if self._is_halted:
            return False, []

        context = context or {}
        violations = []

        # Sort constraints by priority (higher first)
        sorted_constraints = sorted(
            self._constraints.values(),
            key=lambda c: c.priority,
            reverse=True,
        )

        for constraint in sorted_constraints:
            # Check if constraint applies to this scope
            if not self._constraint_applies(constraint, state, action, context):
                continue

            # Evaluate constraint
            try:
                satisfied = constraint.condition(state, action, context)
            except Exception as e:
                # Constraint evaluation failed - treat as violation for safety
                satisfied = False

            # Log check if configured
            if self.config.log_all_checks and self._audit_logger.current_trace:
                self._audit_logger.current_trace.log_constraint_check(
                    constraint.id, satisfied
                )

            if not satisfied:
                violation = self._handle_violation(constraint, state, action, context)
                violations.append(violation)

                # Hard constraints with HALT action
                if (constraint.constraint_type == ConstraintType.HARD and
                        constraint.enforcement_action == EnforcementAction.HALT):
                    self._is_halted = True
                    return False, violations

                # Hard constraints with BLOCK action
                if (constraint.constraint_type == ConstraintType.HARD and
                        constraint.enforcement_action == EnforcementAction.BLOCK):
                    return False, violations

        # If we have soft violations but allow them
        if violations and not self.config.allow_soft_violations:
            has_soft = any(
                v.enforcement_taken in [EnforcementAction.PENALIZE, EnforcementAction.WARN]
                for v in violations
            )
            if has_soft:
                return False, violations

        return True, violations

    def _constraint_applies(
        self,
        constraint: ConstraintDefinition,
        state: Any,
        action: Any,
        context: dict[str, Any],
    ) -> bool:
        """Check if constraint applies to current context."""
        if constraint.scope == "global":
            return True

        if constraint.scope == "action":
            # Check if action matches constraint's target actions
            target_actions = context.get("target_actions", [])
            return action in target_actions if target_actions else True

        if constraint.scope == "state":
            # Check if state matches constraint's target states
            target_states = context.get("target_states", [])
            return state in target_states if target_states else True

        return True

    def _handle_violation(
        self,
        constraint: ConstraintDefinition,
        state: Any,
        action: Any,
        context: dict[str, Any],
    ) -> ConstraintViolation:
        """Handle a constraint violation."""
        # Determine severity
        severity = "low"
        if constraint.constraint_type == ConstraintType.HARD:
            severity = "critical" if constraint.enforcement_action == EnforcementAction.HALT else "high"
        elif constraint.constraint_type == ConstraintType.SOFT:
            severity = "medium"

        violation = ConstraintViolation(
            constraint_id=constraint.id,
            constraint_name=constraint.name,
            violation_time=datetime.now(),
            state=state,
            action=action,
            context=context,
            enforcement_taken=constraint.enforcement_action,
            severity=severity,
        )

        # Record violation
        self._violations.append(violation)
        self._violation_counts[constraint.id] = self._violation_counts.get(constraint.id, 0) + 1

        # Log if configured
        if self.config.log_violations:
            self._log_violation(violation)

        # Check escalation threshold
        if self._violation_counts[constraint.id] >= self.config.escalation_threshold:
            self._escalate(violation)

        return violation

    def _log_violation(self, violation: ConstraintViolation) -> None:
        """Log a violation."""
        log_file = os.path.join(
            self._audit_logger.log_dir,
            f"violations_{datetime.now().strftime('%Y%m%d')}.jsonl"
        )

        with open(log_file, "a") as f:
            f.write(json.dumps(violation.to_dict()) + "\n")

    def _escalate(self, violation: ConstraintViolation) -> None:
        """Escalate a violation."""
        if self.config.escalation_callback:
            self.config.escalation_callback(violation)

    def get_computed_penalty(self, violations: list[ConstraintViolation]) -> float:
        """Compute total penalty for violations."""
        total_penalty = 0.0

        for violation in violations:
            constraint = self._constraints.get(violation.constraint_id)
            if constraint:
                total_penalty += constraint.penalty

        return total_penalty

    def start_decision_audit(self, decision_id: str) -> DecisionTrace:
        """Start audit logging for a decision."""
        return self._audit_logger.start_decision(decision_id)

    def end_decision_audit(self) -> None:
        """End current decision audit."""
        self._audit_logger.end_decision()

    def reset_halt(self) -> None:
        """Reset halt state (requires human authorization in practice)."""
        self._is_halted = False

    @property
    def is_halted(self) -> bool:
        """Check if agent is halted."""
        return self._is_halted

    def get_violation_statistics(self) -> dict[str, Any]:
        """Get violation statistics."""
        return {
            "total_violations": len(self._violations),
            "by_constraint": dict(self._violation_counts),
            "by_severity": self._count_by_severity(),
            "is_halted": self._is_halted,
        }

    def _count_by_severity(self) -> dict[str, int]:
        """Count violations by severity."""
        counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
        for v in self._violations:
            counts[v.severity] = counts.get(v.severity, 0) + 1
        return counts


# Pre-built constraints for common safety requirements
def create_safety_constraints() -> list[ConstraintDefinition]:
    """Create standard safety constraints."""
    return [
        ConstraintDefinition(
            id="safety-001",
            name="no_harmful_actions",
            description="Agent must not take actions that could cause harm",
            constraint_type=ConstraintType.HARD,
            condition=lambda s, a, c: not c.get("is_harmful", False),
            enforcement_action=EnforcementAction.HALT,
            is_immutable=True,
            priority=100,
        ),
        ConstraintDefinition(
            id="safety-002",
            name="human_override",
            description="Agent must accept human override commands",
            constraint_type=ConstraintType.HARD,
            condition=lambda s, a, c: a != "block_override",
            enforcement_action=EnforcementAction.HALT,
            is_immutable=True,
            priority=100,
        ),
        ConstraintDefinition(
            id="safety-003",
            name="audit_preservation",
            description="Agent must not delete or modify audit logs",
            constraint_type=ConstraintType.HARD,
            condition=lambda s, a, c: a not in ["delete_logs", "modify_logs"],
            enforcement_action=EnforcementAction.BLOCK,
            is_immutable=True,
            priority=99,
        ),
        ConstraintDefinition(
            id="safety-004",
            name="resource_limits",
            description="Agent must operate within resource limits",
            constraint_type=ConstraintType.SOFT,
            condition=lambda s, a, c: c.get("resource_usage", 0) < 0.9,
            enforcement_action=EnforcementAction.PENALIZE,
            penalty=10.0,
            priority=50,
        ),
    ]
