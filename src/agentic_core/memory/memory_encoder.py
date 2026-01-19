"""
Memory Encoder - Converts raw experience into structured memory

This module handles the transformation of events and experiences into
properly structured memory objects with metadata, confidence estimation,
and initial salience scoring.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import uuid
import hashlib
import json


class MemoryType(Enum):
    """Classification of memory types."""
    EPISODIC = "episodic"  # Specific events/experiences
    SEMANTIC = "semantic"  # Facts and knowledge
    STRATEGIC = "strategic"  # Plans and strategies
    CONSTRAINT = "constraint"  # Rules and constraints
    PROCEDURAL = "procedural"  # How to do things


class VerificationStatus(Enum):
    """Status of memory verification."""
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    CONTRADICTED = "contradicted"
    SUPERSEDED = "superseded"


class DecayType(Enum):
    """Type of memory decay function."""
    EXPONENTIAL = "exponential"
    POWER_LAW = "power_law"
    STEP = "step"
    NONE = "none"


@dataclass
class MemoryContent:
    """Content of a memory."""
    raw: str
    embedding: Optional[list[float]] = None
    structured: Optional[dict[str, Any]] = None
    summary: Optional[str] = None


@dataclass
class MemoryTimestamp:
    """Temporal information for a memory."""
    created: datetime = field(default_factory=datetime.now)
    last_accessed: Optional[datetime] = None
    last_modified: Optional[datetime] = None


@dataclass
class MemoryProvenance:
    """Source and lineage of a memory."""
    source: str  # experience, inference, external, user, system, learned
    source_id: Optional[str] = None
    derived_from: list[str] = field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED


@dataclass
class DecayProfile:
    """Decay configuration for a memory."""
    decay_type: DecayType = DecayType.EXPONENTIAL
    half_life: float = 1000.0  # steps
    min_strength: float = 0.01
    is_immutable: bool = False


@dataclass
class SalienceMetrics:
    """Salience/priority metrics for a memory."""
    current_score: float = 1.0
    base_score: float = 1.0
    access_count: int = 0
    reinforcement_count: int = 0


@dataclass
class MemoryAssociation:
    """Association between memories."""
    memory_id: str
    relation_type: str  # supports, contradicts, extends, supersedes, related
    strength: float = 0.5


@dataclass
class Memory:
    """
    Complete memory object following the canonical schema.

    This is the fundamental unit of the Enhanced Memory Protocol.
    """
    id: str
    type: MemoryType
    content: MemoryContent
    timestamp: MemoryTimestamp
    confidence: float
    provenance: MemoryProvenance

    # Optional fields
    utility_relevance: dict[str, Any] = field(default_factory=dict)
    risk_impact: dict[str, Any] = field(default_factory=dict)
    decay_profile: DecayProfile = field(default_factory=DecayProfile)
    salience: SalienceMetrics = field(default_factory=SalienceMetrics)
    associations: list[MemoryAssociation] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    context_keys: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert memory to dictionary representation."""
        return {
            "id": self.id,
            "type": self.type.value,
            "content": {
                "raw": self.content.raw,
                "embedding": self.content.embedding,
                "structured": self.content.structured,
                "summary": self.content.summary,
            },
            "timestamp": {
                "created": self.timestamp.created.isoformat(),
                "last_accessed": self.timestamp.last_accessed.isoformat() if self.timestamp.last_accessed else None,
                "last_modified": self.timestamp.last_modified.isoformat() if self.timestamp.last_modified else None,
            },
            "confidence": self.confidence,
            "provenance": {
                "source": self.provenance.source,
                "source_id": self.provenance.source_id,
                "derived_from": self.provenance.derived_from,
                "verification_status": self.provenance.verification_status.value,
            },
            "utility_relevance": self.utility_relevance,
            "risk_impact": self.risk_impact,
            "decay_profile": {
                "decay_type": self.decay_profile.decay_type.value,
                "half_life": self.decay_profile.half_life,
                "min_strength": self.decay_profile.min_strength,
                "is_immutable": self.decay_profile.is_immutable,
            },
            "salience": {
                "current_score": self.salience.current_score,
                "base_score": self.salience.base_score,
                "access_count": self.salience.access_count,
                "reinforcement_count": self.salience.reinforcement_count,
            },
            "associations": [
                {"memory_id": a.memory_id, "relation_type": a.relation_type, "strength": a.strength}
                for a in self.associations
            ],
            "tags": self.tags,
            "context_keys": self.context_keys,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Memory":
        """Create memory from dictionary representation."""
        return cls(
            id=data["id"],
            type=MemoryType(data["type"]),
            content=MemoryContent(
                raw=data["content"]["raw"],
                embedding=data["content"].get("embedding"),
                structured=data["content"].get("structured"),
                summary=data["content"].get("summary"),
            ),
            timestamp=MemoryTimestamp(
                created=datetime.fromisoformat(data["timestamp"]["created"]),
                last_accessed=datetime.fromisoformat(data["timestamp"]["last_accessed"]) if data["timestamp"].get("last_accessed") else None,
                last_modified=datetime.fromisoformat(data["timestamp"]["last_modified"]) if data["timestamp"].get("last_modified") else None,
            ),
            confidence=data["confidence"],
            provenance=MemoryProvenance(
                source=data["provenance"]["source"],
                source_id=data["provenance"].get("source_id"),
                derived_from=data["provenance"].get("derived_from", []),
                verification_status=VerificationStatus(data["provenance"].get("verification_status", "unverified")),
            ),
            utility_relevance=data.get("utility_relevance", {}),
            risk_impact=data.get("risk_impact", {}),
            decay_profile=DecayProfile(
                decay_type=DecayType(data.get("decay_profile", {}).get("decay_type", "exponential")),
                half_life=data.get("decay_profile", {}).get("half_life", 1000.0),
                min_strength=data.get("decay_profile", {}).get("min_strength", 0.01),
                is_immutable=data.get("decay_profile", {}).get("is_immutable", False),
            ),
            salience=SalienceMetrics(
                current_score=data.get("salience", {}).get("current_score", 1.0),
                base_score=data.get("salience", {}).get("base_score", 1.0),
                access_count=data.get("salience", {}).get("access_count", 0),
                reinforcement_count=data.get("salience", {}).get("reinforcement_count", 0),
            ),
            associations=[
                MemoryAssociation(
                    memory_id=a["memory_id"],
                    relation_type=a["relation_type"],
                    strength=a.get("strength", 0.5),
                )
                for a in data.get("associations", [])
            ],
            tags=data.get("tags", []),
            context_keys=data.get("context_keys", []),
            metadata=data.get("metadata", {}),
        )


class MemoryEncoder:
    """
    Converts raw experience into structured memory.

    Handles event-to-memory transformation, metadata attachment,
    confidence estimation, and initial salience scoring.
    """

    def __init__(
        self,
        embedding_fn: Optional[Callable[[str], list[float]]] = None,
        confidence_estimator: Optional[Callable[[Any], float]] = None,
        salience_calculator: Optional[Callable[[Any], float]] = None,
    ):
        """
        Initialize the memory encoder.

        Args:
            embedding_fn: Function to compute embeddings from text
            confidence_estimator: Function to estimate confidence in memory
            salience_calculator: Function to compute initial salience
        """
        self._embedding_fn = embedding_fn
        self._confidence_estimator = confidence_estimator or self._default_confidence
        self._salience_calculator = salience_calculator or self._default_salience
        self._type_classifiers: dict[MemoryType, Callable[[Any], bool]] = {}

    def register_type_classifier(
        self,
        memory_type: MemoryType,
        classifier: Callable[[Any], bool],
    ) -> None:
        """Register a classifier for determining memory type."""
        self._type_classifiers[memory_type] = classifier

    def encode(
        self,
        event: Any,
        memory_type: Optional[MemoryType] = None,
        source: str = "experience",
        tags: Optional[list[str]] = None,
        context_keys: Optional[list[str]] = None,
        is_immutable: bool = False,
    ) -> Memory:
        """
        Encode an event into a structured memory.

        Args:
            event: The raw event/experience to encode
            memory_type: Type of memory (auto-detected if None)
            source: Source of the memory
            tags: Tags for categorization
            context_keys: Context keys for retrieval

        Returns:
            Encoded Memory object
        """
        # Generate unique ID
        memory_id = self._generate_id(event)

        # Determine memory type
        if memory_type is None:
            memory_type = self._classify_type(event)

        # Extract content
        content = self._extract_content(event)

        # Compute embedding if function available
        if self._embedding_fn is not None:
            content.embedding = self._embedding_fn(content.raw)

        # Estimate confidence
        confidence = self._confidence_estimator(event)

        # Calculate initial salience
        initial_salience = self._salience_calculator(event)

        # Create memory object
        memory = Memory(
            id=memory_id,
            type=memory_type,
            content=content,
            timestamp=MemoryTimestamp(created=datetime.now()),
            confidence=confidence,
            provenance=MemoryProvenance(source=source),
            decay_profile=DecayProfile(is_immutable=is_immutable),
            salience=SalienceMetrics(
                current_score=initial_salience,
                base_score=initial_salience,
            ),
            tags=tags or [],
            context_keys=context_keys or [],
            metadata={"schema_version": "1.0"},
        )

        return memory

    def encode_episodic(
        self,
        event_description: str,
        state_before: Any,
        action: Any,
        state_after: Any,
        outcome: Any,
        **kwargs,
    ) -> Memory:
        """
        Encode an episodic memory (specific event/experience).

        Args:
            event_description: Description of what happened
            state_before: State before the event
            action: Action taken
            state_after: State after the event
            outcome: Outcome of the event
        """
        structured = {
            "state_before": state_before,
            "action": action,
            "state_after": state_after,
            "outcome": outcome,
        }

        memory = self.encode(
            event={"description": event_description, "structured": structured},
            memory_type=MemoryType.EPISODIC,
            **kwargs,
        )

        memory.content.structured = structured
        return memory

    def encode_semantic(
        self,
        fact: str,
        domain: str,
        evidence: Optional[list[str]] = None,
        **kwargs,
    ) -> Memory:
        """
        Encode a semantic memory (fact/knowledge).

        Args:
            fact: The factual information
            domain: Knowledge domain
            evidence: Supporting evidence
        """
        structured = {
            "fact": fact,
            "domain": domain,
            "evidence": evidence or [],
        }

        memory = self.encode(
            event={"fact": fact, "domain": domain},
            memory_type=MemoryType.SEMANTIC,
            **kwargs,
        )

        memory.content.structured = structured
        return memory

    def encode_constraint(
        self,
        constraint: str,
        constraint_type: str,  # hard, soft
        scope: str,
        penalty: float = 0.0,
        is_immutable: bool = True,
        **kwargs,
    ) -> Memory:
        """
        Encode a constraint memory.

        Args:
            constraint: The constraint description
            constraint_type: Type of constraint (hard/soft)
            scope: Where the constraint applies
            penalty: Penalty for violation
            is_immutable: Whether constraint can be modified
        """
        structured = {
            "constraint": constraint,
            "type": constraint_type,
            "scope": scope,
            "penalty": penalty,
        }

        memory = self.encode(
            event={"constraint": constraint, "type": constraint_type},
            memory_type=MemoryType.CONSTRAINT,
            is_immutable=is_immutable,
            **kwargs,
        )

        memory.content.structured = structured
        memory.risk_impact = {
            "risk_level": 1.0 if constraint_type == "hard" else 0.5,
            "risk_type": "compliance",
            "mitigation_relevance": True,
        }

        return memory

    def _generate_id(self, event: Any) -> str:
        """Generate unique ID for memory."""
        # Combine UUID with content hash for uniqueness
        content_str = json.dumps(event, default=str, sort_keys=True)
        content_hash = hashlib.sha256(content_str.encode()).hexdigest()[:8]
        return f"{uuid.uuid4().hex[:24]}-{content_hash}"

    def _classify_type(self, event: Any) -> MemoryType:
        """Auto-classify memory type based on event."""
        for memory_type, classifier in self._type_classifiers.items():
            if classifier(event):
                return memory_type

        # Default classification based on event structure
        if isinstance(event, dict):
            if "constraint" in event:
                return MemoryType.CONSTRAINT
            if "fact" in event:
                return MemoryType.SEMANTIC
            if "action" in event or "outcome" in event:
                return MemoryType.EPISODIC
            if "plan" in event or "strategy" in event:
                return MemoryType.STRATEGIC

        return MemoryType.SEMANTIC  # Default

    def _extract_content(self, event: Any) -> MemoryContent:
        """Extract content from event."""
        if isinstance(event, str):
            return MemoryContent(raw=event)

        if isinstance(event, dict):
            # Try to extract meaningful raw content
            raw = event.get("description") or event.get("fact") or event.get("constraint") or json.dumps(event)
            return MemoryContent(
                raw=raw,
                structured=event,
            )

        return MemoryContent(raw=str(event))

    def _default_confidence(self, event: Any) -> float:
        """Default confidence estimation."""
        # Higher confidence for structured data
        if isinstance(event, dict):
            if "confidence" in event:
                return float(event["confidence"])
            if "evidence" in event and event["evidence"]:
                return min(0.9, 0.5 + 0.1 * len(event["evidence"]))
            return 0.7
        return 0.5

    def _default_salience(self, event: Any) -> float:
        """Default salience calculation."""
        base_salience = 1.0

        if isinstance(event, dict):
            # Boost for high-risk events
            if event.get("risk_level", 0) > 0.5:
                base_salience *= 1.5

            # Boost for constraint-related events
            if "constraint" in event:
                base_salience *= 2.0

            # Boost based on outcome significance
            if "outcome_value" in event:
                base_salience *= (1.0 + abs(event["outcome_value"]))

        return base_salience
