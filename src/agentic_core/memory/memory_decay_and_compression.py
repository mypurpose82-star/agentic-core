"""
Memory Decay and Compression - Intentional forgetting and summarization

This module keeps memory lean and strategic through:
- Temporal decay functions
- Utility-based pruning
- Memory compression rules
- Supersession logic
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Optional
import math

from agentic_core.memory.memory_encoder import (
    Memory,
    MemoryType,
    DecayType,
    MemoryContent,
    VerificationStatus,
)


@dataclass
class DecayConfig:
    """Configuration for memory decay."""

    # Global decay settings
    default_half_life: float = 1000.0  # steps
    min_strength_threshold: float = 0.01
    decay_check_interval: int = 100  # Check every N steps

    # Type-specific half-lives
    type_half_lives: dict[str, float] = None

    # Decay modifiers
    high_salience_protection: float = 2.0  # Multiplier for high-salience memories
    high_salience_threshold: float = 0.8
    reinforcement_bonus: float = 1.5  # Half-life multiplier per reinforcement

    # Immutable protection
    protect_constraints: bool = True
    protect_high_risk: bool = True
    high_risk_threshold: float = 0.9

    def __post_init__(self):
        if self.type_half_lives is None:
            self.type_half_lives = {
                "constraint": float("inf"),  # Never decay
                "strategic": 5000.0,
                "semantic": 2000.0,
                "episodic": 500.0,
                "procedural": 3000.0,
            }


@dataclass
class CompressionConfig:
    """Configuration for memory compression."""

    # Compression triggers
    min_memories_before_compression: int = 100
    compression_ratio_target: float = 0.7  # Target 70% of original size

    # Summarization settings
    max_summary_length: int = 500
    preserve_structured_data: bool = True

    # Merge settings
    similarity_threshold_for_merge: float = 0.85
    max_memories_to_merge: int = 5

    # Supersession
    enable_supersession: bool = True
    supersession_confidence_threshold: float = 0.8


class MemoryDecayEngine:
    """
    Implements temporal decay for memories.

    Memories naturally decay over time unless reinforced,
    keeping the memory system lean and focused on relevant information.
    """

    def __init__(self, config: Optional[DecayConfig] = None):
        self.config = config or DecayConfig()
        self._current_step = 0
        self._decay_history: list[dict[str, Any]] = []

    def step(self, steps: int = 1) -> None:
        """Advance time by specified steps."""
        self._current_step += steps

    def compute_strength(self, memory: Memory) -> float:
        """
        Compute current strength of a memory based on decay.

        Args:
            memory: Memory to evaluate

        Returns:
            Current strength (0.0 to 1.0)
        """
        # Immutable memories don't decay
        if memory.decay_profile.is_immutable:
            return 1.0

        # Check protection rules
        if self._is_protected(memory):
            return max(0.5, memory.salience.current_score)

        # Get effective half-life
        half_life = self._get_effective_half_life(memory)

        # Calculate decay based on type
        if memory.decay_profile.decay_type == DecayType.NONE:
            return 1.0

        elif memory.decay_profile.decay_type == DecayType.EXPONENTIAL:
            strength = self._exponential_decay(half_life)

        elif memory.decay_profile.decay_type == DecayType.POWER_LAW:
            strength = self._power_law_decay(half_life)

        elif memory.decay_profile.decay_type == DecayType.STEP:
            strength = self._step_decay(half_life)

        else:
            strength = self._exponential_decay(half_life)

        return max(memory.decay_profile.min_strength, strength)

    def apply_decay(self, memories: list[Memory]) -> tuple[list[Memory], list[Memory]]:
        """
        Apply decay to memories and identify those to prune.

        Args:
            memories: List of memories to process

        Returns:
            Tuple of (surviving_memories, pruned_memories)
        """
        surviving = []
        pruned = []

        for memory in memories:
            strength = self.compute_strength(memory)

            if strength < self.config.min_strength_threshold:
                pruned.append(memory)
                self._decay_history.append({
                    "memory_id": memory.id,
                    "step": self._current_step,
                    "final_strength": strength,
                    "reason": "decay_threshold",
                })
            else:
                # Update memory strength (stored as salience modifier)
                memory.salience.current_score *= strength
                surviving.append(memory)

        return surviving, pruned

    def should_run_decay(self) -> bool:
        """Check if decay should be run based on interval."""
        return self._current_step % self.config.decay_check_interval == 0

    def _is_protected(self, memory: Memory) -> bool:
        """Check if memory is protected from decay."""
        # Constraint protection
        if self.config.protect_constraints and memory.type == MemoryType.CONSTRAINT:
            return True

        # High risk protection
        if self.config.protect_high_risk:
            risk_level = memory.risk_impact.get("risk_level", 0.0)
            if risk_level >= self.config.high_risk_threshold:
                return True

        return False

    def _get_effective_half_life(self, memory: Memory) -> float:
        """Get effective half-life considering modifiers."""
        # Base half-life from type or memory profile
        base_half_life = self.config.type_half_lives.get(
            memory.type.value,
            memory.decay_profile.half_life,
        )

        # Apply reinforcement bonus
        reinforcements = memory.salience.reinforcement_count
        half_life = base_half_life * (self.config.reinforcement_bonus ** reinforcements)

        # Apply high-salience protection
        if memory.salience.base_score >= self.config.high_salience_threshold:
            half_life *= self.config.high_salience_protection

        return half_life

    def _exponential_decay(self, half_life: float) -> float:
        """Exponential decay function."""
        if half_life == float("inf"):
            return 1.0
        return math.exp(-math.log(2) * self._current_step / half_life)

    def _power_law_decay(self, half_life: float, alpha: float = 1.0) -> float:
        """Power law decay function."""
        if half_life == float("inf"):
            return 1.0
        t = max(1, self._current_step)
        t0 = half_life / (2 ** (1 / alpha) - 1)
        return (t0 / (t0 + t)) ** alpha

    def _step_decay(self, half_life: float) -> float:
        """Step function decay."""
        if half_life == float("inf"):
            return 1.0
        steps = self._current_step / half_life
        return 0.5 ** int(steps)


class CompressionEngine:
    """
    Implements memory compression and summarization.

    Keeps memory storage efficient by:
    - Summarizing old detailed memories
    - Merging similar memories
    - Superseding outdated information
    """

    def __init__(
        self,
        config: Optional[CompressionConfig] = None,
        summarizer: Optional[Callable[[str], str]] = None,
        similarity_fn: Optional[Callable[[Memory, Memory], float]] = None,
    ):
        self.config = config or CompressionConfig()
        self._summarizer = summarizer or self._default_summarizer
        self._similarity_fn = similarity_fn or self._default_similarity
        self._compression_history: list[dict[str, Any]] = []

    def should_compress(self, memories: list[Memory]) -> bool:
        """Check if compression should be triggered."""
        return len(memories) >= self.config.min_memories_before_compression

    def compress(self, memories: list[Memory]) -> list[Memory]:
        """
        Compress a set of memories.

        Args:
            memories: Memories to compress

        Returns:
            Compressed list of memories
        """
        result = memories.copy()

        # Step 1: Supersession
        if self.config.enable_supersession:
            result = self._apply_supersession(result)

        # Step 2: Merge similar memories
        result = self._merge_similar(result)

        # Step 3: Summarize verbose memories
        result = self._summarize_verbose(result)

        return result

    def compress_memory(self, memory: Memory) -> Memory:
        """
        Compress a single memory.

        Args:
            memory: Memory to compress

        Returns:
            Compressed memory
        """
        # Generate summary if not present
        if memory.content.summary is None:
            memory.content.summary = self._summarizer(memory.content.raw)

        # Increment compression level
        memory.metadata["compression_level"] = memory.metadata.get("compression_level", 0) + 1

        return memory

    def merge_memories(self, memories: list[Memory]) -> Memory:
        """
        Merge multiple memories into one.

        Args:
            memories: Memories to merge

        Returns:
            Merged memory
        """
        if not memories:
            raise ValueError("Cannot merge empty list")

        if len(memories) == 1:
            return memories[0]

        # Use most recent as base
        memories.sort(key=lambda m: m.timestamp.created, reverse=True)
        base = memories[0]

        # Combine content
        combined_raw = "\n---\n".join(m.content.raw for m in memories)
        summary = self._summarizer(combined_raw)

        # Combine structured data if present
        combined_structured = {}
        for m in memories:
            if m.content.structured:
                combined_structured.update(m.content.structured)

        # Create merged memory
        merged = Memory(
            id=base.id,  # Keep base ID
            type=base.type,
            content=MemoryContent(
                raw=combined_raw[:1000],  # Truncate raw
                embedding=base.content.embedding,  # Keep base embedding
                structured=combined_structured if combined_structured else None,
                summary=summary,
            ),
            timestamp=base.timestamp,
            confidence=max(m.confidence for m in memories),
            provenance=base.provenance,
            utility_relevance=base.utility_relevance,
            risk_impact=base.risk_impact,
            decay_profile=base.decay_profile,
            salience=base.salience,
            tags=list(set(tag for m in memories for tag in m.tags)),
            context_keys=list(set(key for m in memories for key in m.context_keys)),
            metadata={
                "merged_from": [m.id for m in memories],
                "compression_level": max(m.metadata.get("compression_level", 0) for m in memories) + 1,
            },
        )

        # Add associations from merged memories
        merged.associations = base.associations.copy()
        for m in memories[1:]:
            merged.provenance.derived_from.append(m.id)

        self._compression_history.append({
            "type": "merge",
            "source_ids": [m.id for m in memories],
            "result_id": merged.id,
        })

        return merged

    def supersede_memory(
        self,
        old_memory: Memory,
        new_memory: Memory,
    ) -> tuple[Memory, Memory]:
        """
        Mark old memory as superseded by new memory.

        Args:
            old_memory: Memory being superseded
            new_memory: Superseding memory

        Returns:
            Tuple of (updated_old, updated_new)
        """
        # Update old memory
        old_memory.provenance.verification_status = VerificationStatus.SUPERSEDED

        # Add association
        from agentic_core.memory.memory_encoder import MemoryAssociation

        old_memory.associations.append(
            MemoryAssociation(
                memory_id=new_memory.id,
                relation_type="supersedes",
                strength=1.0,
            )
        )

        # Update new memory
        new_memory.provenance.derived_from.append(old_memory.id)
        new_memory.associations.append(
            MemoryAssociation(
                memory_id=old_memory.id,
                relation_type="supersedes",
                strength=1.0,
            )
        )

        self._compression_history.append({
            "type": "supersession",
            "old_id": old_memory.id,
            "new_id": new_memory.id,
        })

        return old_memory, new_memory

    def _apply_supersession(self, memories: list[Memory]) -> list[Memory]:
        """Apply supersession logic to memory list."""
        # Group by content similarity
        result = []
        processed_ids = set()

        for memory in memories:
            if memory.id in processed_ids:
                continue

            # Find potential supersession candidates
            candidates = [
                m for m in memories
                if m.id != memory.id
                and m.id not in processed_ids
                and m.type == memory.type
                and self._similarity_fn(memory, m) > self.config.similarity_threshold_for_merge
            ]

            if candidates:
                # Keep the one with highest confidence
                all_candidates = [memory] + candidates
                all_candidates.sort(key=lambda m: (m.confidence, m.timestamp.created), reverse=True)

                winner = all_candidates[0]
                for loser in all_candidates[1:]:
                    if loser.confidence < self.config.supersession_confidence_threshold:
                        loser.provenance.verification_status = VerificationStatus.SUPERSEDED
                        processed_ids.add(loser.id)

                result.append(winner)
                processed_ids.add(winner.id)
            else:
                result.append(memory)
                processed_ids.add(memory.id)

        return result

    def _merge_similar(self, memories: list[Memory]) -> list[Memory]:
        """Merge highly similar memories."""
        result = []
        processed_ids = set()

        for memory in memories:
            if memory.id in processed_ids:
                continue

            # Find similar memories to merge
            similar = [
                m for m in memories
                if m.id != memory.id
                and m.id not in processed_ids
                and m.type == memory.type
                and self._similarity_fn(memory, m) >= self.config.similarity_threshold_for_merge
            ]

            if similar and len(similar) < self.config.max_memories_to_merge:
                to_merge = [memory] + similar
                merged = self.merge_memories(to_merge)
                result.append(merged)
                processed_ids.update(m.id for m in to_merge)
            else:
                result.append(memory)
                processed_ids.add(memory.id)

        return result

    def _summarize_verbose(self, memories: list[Memory]) -> list[Memory]:
        """Summarize memories with verbose content."""
        for memory in memories:
            if len(memory.content.raw) > self.config.max_summary_length * 2:
                if memory.content.summary is None:
                    memory.content.summary = self._summarizer(memory.content.raw)

        return memories

    def _default_summarizer(self, text: str) -> str:
        """Default summarization (truncation)."""
        if len(text) <= self.config.max_summary_length:
            return text
        return text[: self.config.max_summary_length - 3] + "..."

    def _default_similarity(self, m1: Memory, m2: Memory) -> float:
        """Default similarity based on embeddings or content."""
        # Use embeddings if available
        if m1.content.embedding and m2.content.embedding:
            return self._cosine_similarity(m1.content.embedding, m2.content.embedding)

        # Fall back to tag overlap
        tags1 = set(m1.tags)
        tags2 = set(m2.tags)
        if tags1 and tags2:
            return len(tags1 & tags2) / len(tags1 | tags2)

        return 0.0

    def _cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity."""
        if len(a) != len(b):
            return 0.0
        dot = sum(ai * bi for ai, bi in zip(a, b))
        norm_a = math.sqrt(sum(ai * ai for ai in a))
        norm_b = math.sqrt(sum(bi * bi for bi in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
