"""
Environment Observer - Ingests environment signals

This module handles sensors/APIs, data normalization, missing data handling,
and confidence tagging. It separates observation from belief.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import random


class ObservationQuality(Enum):
    """Quality level of an observation."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    MISSING = "missing"
    STALE = "stale"


@dataclass
class Observation:
    """A single observation from the environment."""

    variable_name: str
    value: Any
    timestamp: datetime = field(default_factory=datetime.now)

    # Quality metadata
    quality: ObservationQuality = ObservationQuality.HIGH
    confidence: float = 1.0
    noise_estimate: float = 0.0

    # Source information
    source: str = "unknown"
    source_id: Optional[str] = None

    # Processing flags
    is_normalized: bool = False
    is_interpolated: bool = False
    raw_value: Optional[Any] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "variable_name": self.variable_name,
            "value": self.value,
            "timestamp": self.timestamp.isoformat(),
            "quality": self.quality.value,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass
class ObserverConfig:
    """Configuration for environment observer."""

    # Staleness thresholds (seconds)
    staleness_threshold: float = 60.0
    critical_staleness_threshold: float = 300.0

    # Missing data handling
    interpolate_missing: bool = True
    max_interpolation_gap: int = 5  # Maximum steps to interpolate

    # Normalization
    normalize_observations: bool = True
    clip_outliers: bool = True
    outlier_threshold: float = 3.0  # Standard deviations

    # Confidence decay
    confidence_decay_rate: float = 0.95  # Per step for stale data

    # Aggregation
    aggregate_multiple_sources: bool = True
    aggregation_method: str = "weighted_mean"  # weighted_mean, median, max_confidence


class ObservationSource(ABC):
    """Abstract base for observation sources (sensors, APIs, etc.)."""

    def __init__(self, source_id: str, reliability: float = 1.0):
        self.source_id = source_id
        self.reliability = reliability
        self._last_observation: Optional[Observation] = None

    @abstractmethod
    def observe(self, variable_name: str) -> Optional[Observation]:
        """Get observation for a variable."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check if source is currently available."""
        pass


class DirectSource(ObservationSource):
    """Direct value source (for testing or known values)."""

    def __init__(self, source_id: str, values: dict[str, Any]):
        super().__init__(source_id, reliability=1.0)
        self._values = values

    def observe(self, variable_name: str) -> Optional[Observation]:
        if variable_name in self._values:
            return Observation(
                variable_name=variable_name,
                value=self._values[variable_name],
                source=self.source_id,
                confidence=self.reliability,
            )
        return None

    def is_available(self) -> bool:
        return True

    def set_value(self, variable_name: str, value: Any) -> None:
        """Update a value."""
        self._values[variable_name] = value


class NoisySource(ObservationSource):
    """Source that adds noise to true values."""

    def __init__(
        self,
        source_id: str,
        true_source: ObservationSource,
        noise_std: float = 0.1,
    ):
        super().__init__(source_id, reliability=0.9)
        self._true_source = true_source
        self._noise_std = noise_std

    def observe(self, variable_name: str) -> Optional[Observation]:
        true_obs = self._true_source.observe(variable_name)
        if true_obs is None:
            return None

        # Add noise
        if isinstance(true_obs.value, (int, float)):
            noisy_value = true_obs.value + random.gauss(0, self._noise_std)
            return Observation(
                variable_name=variable_name,
                value=noisy_value,
                source=self.source_id,
                confidence=self.reliability,
                noise_estimate=self._noise_std,
                raw_value=true_obs.value,
            )

        return true_obs

    def is_available(self) -> bool:
        return self._true_source.is_available()


class EnvironmentObserver:
    """
    Ingests environment signals from multiple sources.

    Handles:
    - Sensors / APIs integration
    - Data normalization
    - Missing data handling
    - Confidence tagging

    This separates observation from belief - raw observations are
    processed here before being used to update beliefs.
    """

    def __init__(self, config: Optional[ObserverConfig] = None):
        self.config = config or ObserverConfig()
        self._sources: dict[str, list[ObservationSource]] = {}  # variable -> sources
        self._normalizers: dict[str, Callable[[Any], Any]] = {}
        self._observation_history: dict[str, list[Observation]] = {}
        self._statistics: dict[str, dict[str, float]] = {}  # variable -> {mean, std}

    def register_source(
        self,
        variable_name: str,
        source: ObservationSource,
    ) -> None:
        """Register an observation source for a variable."""
        if variable_name not in self._sources:
            self._sources[variable_name] = []
        self._sources[variable_name].append(source)

    def set_normalizer(
        self,
        variable_name: str,
        normalizer: Callable[[Any], Any],
    ) -> None:
        """Set normalization function for a variable."""
        self._normalizers[variable_name] = normalizer

    def update_statistics(
        self,
        variable_name: str,
        mean: float,
        std: float,
    ) -> None:
        """Update statistics for normalization."""
        self._statistics[variable_name] = {"mean": mean, "std": std}

    def observe(self, variable_name: str) -> Optional[Observation]:
        """
        Get observation for a variable.

        Aggregates from multiple sources if available,
        handles missing data, and normalizes.

        Args:
            variable_name: Variable to observe

        Returns:
            Processed observation or None if unavailable
        """
        sources = self._sources.get(variable_name, [])

        if not sources:
            return self._handle_missing(variable_name)

        # Collect observations from all available sources
        observations = []
        for source in sources:
            if source.is_available():
                obs = source.observe(variable_name)
                if obs is not None:
                    observations.append(obs)

        if not observations:
            return self._handle_missing(variable_name)

        # Aggregate if multiple observations
        if len(observations) > 1 and self.config.aggregate_multiple_sources:
            observation = self._aggregate_observations(observations)
        else:
            observation = observations[0]

        # Normalize
        if self.config.normalize_observations:
            observation = self._normalize(observation)

        # Check staleness
        observation = self._check_staleness(observation)

        # Record history
        self._record_observation(observation)

        return observation

    def observe_all(self, variable_names: list[str]) -> dict[str, Observation]:
        """Observe multiple variables at once."""
        return {
            name: obs
            for name in variable_names
            if (obs := self.observe(name)) is not None
        }

    def get_observation_history(
        self,
        variable_name: str,
        n_recent: int = 10,
    ) -> list[Observation]:
        """Get recent observation history for a variable."""
        history = self._observation_history.get(variable_name, [])
        return history[-n_recent:]

    def _aggregate_observations(
        self,
        observations: list[Observation],
    ) -> Observation:
        """Aggregate multiple observations into one."""
        if self.config.aggregation_method == "weighted_mean":
            return self._weighted_mean_aggregate(observations)
        elif self.config.aggregation_method == "median":
            return self._median_aggregate(observations)
        elif self.config.aggregation_method == "max_confidence":
            return max(observations, key=lambda o: o.confidence)
        else:
            return observations[0]

    def _weighted_mean_aggregate(
        self,
        observations: list[Observation],
    ) -> Observation:
        """Aggregate using confidence-weighted mean."""
        # Only works for numeric values
        numeric_obs = [
            o for o in observations
            if isinstance(o.value, (int, float))
        ]

        if not numeric_obs:
            return observations[0]

        total_weight = sum(o.confidence for o in numeric_obs)
        if total_weight == 0:
            return observations[0]

        weighted_value = sum(
            o.value * o.confidence for o in numeric_obs
        ) / total_weight

        avg_confidence = total_weight / len(numeric_obs)

        return Observation(
            variable_name=numeric_obs[0].variable_name,
            value=weighted_value,
            confidence=avg_confidence,
            source="aggregated",
            noise_estimate=min(o.noise_estimate for o in numeric_obs),
        )

    def _median_aggregate(self, observations: list[Observation]) -> Observation:
        """Aggregate using median."""
        numeric_obs = [
            o for o in observations
            if isinstance(o.value, (int, float))
        ]

        if not numeric_obs:
            return observations[0]

        sorted_obs = sorted(numeric_obs, key=lambda o: o.value)
        median_obs = sorted_obs[len(sorted_obs) // 2]

        return Observation(
            variable_name=median_obs.variable_name,
            value=median_obs.value,
            confidence=sum(o.confidence for o in observations) / len(observations),
            source="aggregated",
        )

    def _normalize(self, observation: Observation) -> Observation:
        """Normalize an observation."""
        # Use custom normalizer if available
        if observation.variable_name in self._normalizers:
            normalizer = self._normalizers[observation.variable_name]
            observation.raw_value = observation.value
            observation.value = normalizer(observation.value)
            observation.is_normalized = True
            return observation

        # Use statistics-based normalization
        if observation.variable_name in self._statistics:
            stats = self._statistics[observation.variable_name]
            if isinstance(observation.value, (int, float)):
                observation.raw_value = observation.value

                # Z-score normalization
                if stats["std"] > 0:
                    normalized = (observation.value - stats["mean"]) / stats["std"]

                    # Clip outliers
                    if self.config.clip_outliers:
                        normalized = max(
                            -self.config.outlier_threshold,
                            min(self.config.outlier_threshold, normalized),
                        )

                    observation.value = normalized
                    observation.is_normalized = True

        return observation

    def _check_staleness(self, observation: Observation) -> Observation:
        """Check and handle observation staleness."""
        age = (datetime.now() - observation.timestamp).total_seconds()

        if age > self.config.critical_staleness_threshold:
            observation.quality = ObservationQuality.STALE
            observation.confidence *= 0.5

        elif age > self.config.staleness_threshold:
            # Decay confidence based on staleness
            decay_factor = self.config.confidence_decay_rate ** (
                age / self.config.staleness_threshold
            )
            observation.confidence *= decay_factor

        return observation

    def _handle_missing(self, variable_name: str) -> Optional[Observation]:
        """Handle missing observation."""
        if not self.config.interpolate_missing:
            return None

        # Try to interpolate from history
        history = self._observation_history.get(variable_name, [])

        if not history:
            return None

        # Check if we can interpolate
        last_obs = history[-1]
        age = (datetime.now() - last_obs.timestamp).total_seconds()

        if age > self.config.max_interpolation_gap * 60:  # Convert to seconds
            return None

        # Return interpolated observation
        return Observation(
            variable_name=variable_name,
            value=last_obs.value,
            quality=ObservationQuality.MISSING,
            confidence=last_obs.confidence * 0.8,
            source="interpolated",
            is_interpolated=True,
        )

    def _record_observation(self, observation: Observation) -> None:
        """Record observation in history."""
        if observation.variable_name not in self._observation_history:
            self._observation_history[observation.variable_name] = []

        self._observation_history[observation.variable_name].append(observation)

        # Trim history
        if len(self._observation_history[observation.variable_name]) > 100:
            self._observation_history[observation.variable_name] = \
                self._observation_history[observation.variable_name][-50:]

    def get_observation_quality_summary(self) -> dict[str, dict[str, Any]]:
        """Get summary of observation quality across variables."""
        summary = {}

        for var_name, history in self._observation_history.items():
            if not history:
                continue

            recent = history[-10:]
            summary[var_name] = {
                "avg_confidence": sum(o.confidence for o in recent) / len(recent),
                "missing_ratio": sum(1 for o in recent if o.quality == ObservationQuality.MISSING) / len(recent),
                "stale_ratio": sum(1 for o in recent if o.quality == ObservationQuality.STALE) / len(recent),
                "last_observation": recent[-1].timestamp.isoformat(),
            }

        return summary
