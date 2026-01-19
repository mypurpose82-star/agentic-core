"""
Memory Retrieval Policy - Controls when and how memory is accessed

This module prevents hallucination and over-retrieval by implementing
intelligent triggers and filters for memory access.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import math

from agentic_core.memory.memory_encoder import Memory, MemoryType
from agentic_core.memory.memory_salience_engine import SalienceEngine


class RetrievalTrigger(Enum):
    """Conditions that trigger memory retrieval."""
    DECISION_UNCERTAINTY = "decision_uncertainty"
    RISK_THRESHOLD_BREACH = "risk_threshold_breach"
    POLICY_CONFLICT = "policy_conflict"
    NOVEL_ENVIRONMENT = "novel_environment"
    EXPLICIT_QUERY = "explicit_query"
    PERIODIC_SCAN = "periodic_scan"
    GOAL_ACTIVATION = "goal_activation"
    CONSTRAINT_CHECK = "constraint_check"


@dataclass
class RetrievalConfig:
    """Configuration for retrieval policy."""

    # Trigger thresholds
    uncertainty_threshold: float = 0.6
    risk_threshold: float = 0.7
    novelty_threshold: float = 0.8

    # Retrieval limits
    max_memories_per_retrieval: int = 10
    min_salience_threshold: float = 0.1
    max_retrieval_depth: int = 3  # For associative retrieval

    # Anti-hallucination
    confidence_floor: float = 0.3  # Don't use memories below this confidence
    require_provenance: bool = True
    max_memory_age_steps: Optional[int] = None  # None = no limit

    # Over-retrieval prevention
    retrieval_cooldown_steps: int = 5
    max_retrievals_per_episode: int = 100

    # Type-specific limits
    type_limits: dict[str, int] = None

    def __post_init__(self):
        if self.type_limits is None:
            self.type_limits = {
                "constraint": 20,  # Always retrieve constraints
                "strategic": 5,
                "episodic": 10,
                "semantic": 15,
                "procedural": 5,
            }


@dataclass
class RetrievalRequest:
    """A request for memory retrieval."""
    trigger: RetrievalTrigger
    query: Optional[str] = None
    query_embedding: Optional[list[float]] = None
    context: dict[str, Any] = field(default_factory=dict)
    memory_types: Optional[list[MemoryType]] = None
    max_results: Optional[int] = None
    min_confidence: Optional[float] = None
    tags: Optional[list[str]] = None
    time_range: Optional[tuple[datetime, datetime]] = None


@dataclass
class RetrievalResult:
    """Result of a memory retrieval operation."""
    memories: list[Memory]
    trigger: RetrievalTrigger
    total_candidates: int
    filtered_count: int
    retrieval_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class MemoryStore(ABC):
    """Abstract interface for memory storage."""

    @abstractmethod
    def get_all(self) -> list[Memory]:
        """Get all memories."""
        pass

    @abstractmethod
    def get_by_type(self, memory_type: MemoryType) -> list[Memory]:
        """Get memories by type."""
        pass

    @abstractmethod
    def get_by_tags(self, tags: list[str]) -> list[Memory]:
        """Get memories by tags."""
        pass

    @abstractmethod
    def search_by_embedding(
        self,
        embedding: list[float],
        top_k: int,
    ) -> list[tuple[Memory, float]]:
        """Search memories by embedding similarity."""
        pass


class InMemoryStore(MemoryStore):
    """Simple in-memory implementation of MemoryStore."""

    def __init__(self):
        self._memories: dict[str, Memory] = {}

    def add(self, memory: Memory) -> None:
        """Add a memory to the store."""
        self._memories[memory.id] = memory

    def remove(self, memory_id: str) -> bool:
        """Remove a memory from the store."""
        if memory_id in self._memories:
            del self._memories[memory_id]
            return True
        return False

    def get(self, memory_id: str) -> Optional[Memory]:
        """Get a memory by ID."""
        return self._memories.get(memory_id)

    def get_all(self) -> list[Memory]:
        """Get all memories."""
        return list(self._memories.values())

    def get_by_type(self, memory_type: MemoryType) -> list[Memory]:
        """Get memories by type."""
        return [m for m in self._memories.values() if m.type == memory_type]

    def get_by_tags(self, tags: list[str]) -> list[Memory]:
        """Get memories with any of the specified tags."""
        tag_set = set(tags)
        return [m for m in self._memories.values() if tag_set & set(m.tags)]

    def search_by_embedding(
        self,
        embedding: list[float],
        top_k: int,
    ) -> list[tuple[Memory, float]]:
        """Search memories by embedding similarity (cosine similarity)."""
        results = []

        for memory in self._memories.values():
            if memory.content.embedding is None:
                continue

            similarity = self._cosine_similarity(embedding, memory.content.embedding)
            results.append((memory, similarity))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if len(a) != len(b):
            return 0.0

        dot_product = sum(ai * bi for ai, bi in zip(a, b))
        norm_a = math.sqrt(sum(ai * ai for ai in a))
        norm_b = math.sqrt(sum(bi * bi for bi in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)


class RetrievalPolicy:
    """
    Controls when and how memory is accessed.

    Implements intelligent triggering to prevent hallucination and
    over-retrieval while ensuring critical memories are available.
    """

    def __init__(
        self,
        memory_store: MemoryStore,
        salience_engine: SalienceEngine,
        config: Optional[RetrievalConfig] = None,
    ):
        self.memory_store = memory_store
        self.salience_engine = salience_engine
        self.config = config or RetrievalConfig()

        self._retrieval_count = 0
        self._last_retrieval_step = -1000
        self._current_step = 0
        self._retrieval_history: list[RetrievalResult] = []

    def step(self) -> None:
        """Advance time step."""
        self._current_step += 1
        self.salience_engine.step()

    def should_retrieve(
        self,
        trigger: RetrievalTrigger,
        context: dict[str, Any],
    ) -> bool:
        """
        Determine if memory retrieval should occur.

        Args:
            trigger: The trigger condition
            context: Current context

        Returns:
            True if retrieval should proceed
        """
        # Check cooldown (except for critical triggers)
        critical_triggers = {
            RetrievalTrigger.RISK_THRESHOLD_BREACH,
            RetrievalTrigger.CONSTRAINT_CHECK,
            RetrievalTrigger.EXPLICIT_QUERY,
        }

        if trigger not in critical_triggers:
            steps_since_last = self._current_step - self._last_retrieval_step
            if steps_since_last < self.config.retrieval_cooldown_steps:
                return False

        # Check episode limit
        if self._retrieval_count >= self.config.max_retrievals_per_episode:
            # Allow critical retrievals even after limit
            if trigger not in critical_triggers:
                return False

        # Trigger-specific checks
        if trigger == RetrievalTrigger.DECISION_UNCERTAINTY:
            uncertainty = context.get("uncertainty", 0.0)
            return uncertainty >= self.config.uncertainty_threshold

        if trigger == RetrievalTrigger.RISK_THRESHOLD_BREACH:
            risk_level = context.get("risk_level", 0.0)
            return risk_level >= self.config.risk_threshold

        if trigger == RetrievalTrigger.NOVEL_ENVIRONMENT:
            novelty = context.get("novelty_score", 0.0)
            return novelty >= self.config.novelty_threshold

        # Default: allow retrieval
        return True

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """
        Retrieve memories based on request.

        Args:
            request: The retrieval request

        Returns:
            RetrievalResult containing matching memories
        """
        import time
        start_time = time.time()

        # Check if retrieval should proceed
        if not self.should_retrieve(request.trigger, request.context):
            return RetrievalResult(
                memories=[],
                trigger=request.trigger,
                total_candidates=0,
                filtered_count=0,
                retrieval_time_ms=0,
                metadata={"blocked": True, "reason": "retrieval_policy"},
            )

        # Get candidate memories
        candidates = self._get_candidates(request)
        total_candidates = len(candidates)

        # Apply filters
        filtered = self._apply_filters(candidates, request)
        filtered_count = total_candidates - len(filtered)

        # Score by salience
        scored = self.salience_engine.compute_salience_batch(filtered)

        # Apply limits
        max_results = request.max_results or self.config.max_memories_per_retrieval
        top_memories = [m for m, _ in scored[:max_results]]

        # Record access
        for memory in top_memories:
            self.salience_engine.record_access(memory)

        # Update state
        self._retrieval_count += 1
        self._last_retrieval_step = self._current_step

        elapsed_ms = (time.time() - start_time) * 1000

        result = RetrievalResult(
            memories=top_memories,
            trigger=request.trigger,
            total_candidates=total_candidates,
            filtered_count=filtered_count,
            retrieval_time_ms=elapsed_ms,
        )

        self._retrieval_history.append(result)

        return result

    def retrieve_constraints(self) -> list[Memory]:
        """
        Retrieve all constraint memories.

        Constraints are always retrievable regardless of cooldowns.
        """
        request = RetrievalRequest(
            trigger=RetrievalTrigger.CONSTRAINT_CHECK,
            memory_types=[MemoryType.CONSTRAINT],
            max_results=self.config.type_limits.get("constraint", 20),
        )

        result = self.retrieve(request)
        return result.memories

    def retrieve_for_decision(
        self,
        uncertainty: float,
        context: dict[str, Any],
        query: Optional[str] = None,
        query_embedding: Optional[list[float]] = None,
    ) -> RetrievalResult:
        """
        Retrieve memories relevant to a decision.

        Args:
            uncertainty: Current decision uncertainty
            context: Decision context
            query: Optional text query
            query_embedding: Optional query embedding

        Returns:
            Retrieved memories
        """
        request = RetrievalRequest(
            trigger=RetrievalTrigger.DECISION_UNCERTAINTY,
            query=query,
            query_embedding=query_embedding,
            context={**context, "uncertainty": uncertainty},
        )

        return self.retrieve(request)

    def retrieve_associative(
        self,
        seed_memory: Memory,
        depth: int = 1,
    ) -> list[Memory]:
        """
        Retrieve memories associated with a seed memory.

        Args:
            seed_memory: Starting memory
            depth: How many association levels to traverse

        Returns:
            Associated memories
        """
        if depth > self.config.max_retrieval_depth:
            depth = self.config.max_retrieval_depth

        retrieved = set()
        to_process = [seed_memory]

        for _ in range(depth):
            next_level = []

            for memory in to_process:
                for assoc in memory.associations:
                    if assoc.memory_id not in retrieved:
                        assoc_memory = self._get_memory_by_id(assoc.memory_id)
                        if assoc_memory is not None:
                            retrieved.add(assoc.memory_id)
                            next_level.append(assoc_memory)

            to_process = next_level

        return list(retrieved)

    def _get_candidates(self, request: RetrievalRequest) -> list[Memory]:
        """Get candidate memories based on request."""
        # If embedding search available
        if request.query_embedding is not None:
            results = self.memory_store.search_by_embedding(
                request.query_embedding,
                top_k=self.config.max_memories_per_retrieval * 3,
            )
            return [m for m, _ in results]

        # If specific types requested
        if request.memory_types:
            candidates = []
            for mem_type in request.memory_types:
                candidates.extend(self.memory_store.get_by_type(mem_type))
            return candidates

        # If tags specified
        if request.tags:
            return self.memory_store.get_by_tags(request.tags)

        # Default: all memories
        return self.memory_store.get_all()

    def _apply_filters(
        self,
        memories: list[Memory],
        request: RetrievalRequest,
    ) -> list[Memory]:
        """Apply filters to candidate memories."""
        filtered = memories

        # Confidence filter
        min_conf = request.min_confidence or self.config.confidence_floor
        filtered = [m for m in filtered if m.confidence >= min_conf]

        # Salience filter
        filtered = [
            m for m in filtered
            if m.salience.current_score >= self.config.min_salience_threshold
        ]

        # Provenance filter
        if self.config.require_provenance:
            filtered = [m for m in filtered if m.provenance.source is not None]

        # Age filter
        if self.config.max_memory_age_steps is not None:
            # Would need proper step tracking per memory
            pass

        # Time range filter
        if request.time_range:
            start, end = request.time_range
            filtered = [
                m for m in filtered
                if start <= m.timestamp.created <= end
            ]

        # Type-specific limits
        type_counts: dict[str, int] = {}
        limited = []

        for memory in filtered:
            type_name = memory.type.value
            limit = self.config.type_limits.get(type_name, 10)
            current = type_counts.get(type_name, 0)

            if current < limit:
                limited.append(memory)
                type_counts[type_name] = current + 1

        return limited

    def _get_memory_by_id(self, memory_id: str) -> Optional[Memory]:
        """Get a memory by ID from store."""
        if isinstance(self.memory_store, InMemoryStore):
            return self.memory_store.get(memory_id)
        # For other stores, would need to implement
        return None

    def reset_episode(self) -> None:
        """Reset episode-specific state."""
        self._retrieval_count = 0
        self._last_retrieval_step = -1000
        self._current_step = 0

    def get_statistics(self) -> dict[str, Any]:
        """Get retrieval statistics."""
        return {
            "total_retrievals": self._retrieval_count,
            "current_step": self._current_step,
            "history_length": len(self._retrieval_history),
        }
