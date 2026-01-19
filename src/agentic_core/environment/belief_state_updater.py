"""
Belief State Updater - Converts observations into beliefs

This module implements Bayesian updates, state estimation, noise filtering,
and confidence propagation. Required when environment is partially observable.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional
import math
import copy

from agentic_core.environment.environment_observer import Observation, ObservationQuality


@dataclass
class BeliefConfig:
    """Configuration for belief state updates."""

    # Bayesian update parameters
    prior_weight: float = 0.3  # Weight given to prior vs observation
    min_confidence: float = 0.01
    max_confidence: float = 0.99

    # Filtering parameters
    use_kalman_filter: bool = True
    process_noise: float = 0.01  # Q in Kalman filter
    measurement_noise: float = 0.1  # R in Kalman filter

    # Confidence propagation
    confidence_decay_rate: float = 0.99  # Per step without observation
    observation_confidence_boost: float = 1.1

    # Uncertainty handling
    high_uncertainty_threshold: float = 0.7
    require_confirmation_above: float = 0.5  # Require multiple observations


@dataclass
class BeliefDistribution:
    """Probability distribution representing belief about a variable."""

    # Point estimate
    mean: float = 0.0
    variance: float = 1.0

    # Confidence in this belief
    confidence: float = 0.5

    # Support for categorical variables
    probabilities: Optional[dict[Any, float]] = None

    # Metadata
    last_updated: datetime = field(default_factory=datetime.now)
    update_count: int = 0
    observation_count: int = 0

    @property
    def std(self) -> float:
        """Standard deviation."""
        return math.sqrt(self.variance)

    @property
    def uncertainty(self) -> float:
        """Uncertainty level (inverse of confidence)."""
        return 1.0 - self.confidence

    def sample(self) -> float:
        """Sample from the belief distribution."""
        import random
        return random.gauss(self.mean, self.std)

    def pdf(self, x: float) -> float:
        """Probability density at x (Gaussian)."""
        if self.variance <= 0:
            return 1.0 if x == self.mean else 0.0
        coef = 1.0 / math.sqrt(2 * math.pi * self.variance)
        exponent = -((x - self.mean) ** 2) / (2 * self.variance)
        return coef * math.exp(exponent)

    def credible_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Get credible interval."""
        import scipy.stats as stats
        z = stats.norm.ppf((1 + level) / 2)
        return (self.mean - z * self.std, self.mean + z * self.std)


@dataclass
class BeliefState:
    """Complete belief state over all variables."""

    beliefs: dict[str, BeliefDistribution] = field(default_factory=dict)
    step: int = 0
    timestamp: datetime = field(default_factory=datetime.now)

    def get_belief(self, variable_name: str) -> Optional[BeliefDistribution]:
        """Get belief for a variable."""
        return self.beliefs.get(variable_name)

    def set_belief(self, variable_name: str, belief: BeliefDistribution) -> None:
        """Set belief for a variable."""
        self.beliefs[variable_name] = belief

    def get_point_estimates(self) -> dict[str, float]:
        """Get point estimates for all variables."""
        return {name: b.mean for name, b in self.beliefs.items()}

    def get_confidence_vector(self) -> dict[str, float]:
        """Get confidence levels for all variables."""
        return {name: b.confidence for name, b in self.beliefs.items()}

    def get_high_uncertainty_variables(self, threshold: float = 0.5) -> list[str]:
        """Get variables with high uncertainty."""
        return [
            name for name, b in self.beliefs.items()
            if b.uncertainty > threshold
        ]

    def clone(self) -> "BeliefState":
        """Create a deep copy."""
        return BeliefState(
            beliefs={name: copy.deepcopy(b) for name, b in self.beliefs.items()},
            step=self.step,
            timestamp=datetime.now(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "step": self.step,
            "timestamp": self.timestamp.isoformat(),
            "beliefs": {
                name: {
                    "mean": b.mean,
                    "variance": b.variance,
                    "confidence": b.confidence,
                }
                for name, b in self.beliefs.items()
            },
        }


class BeliefUpdater(ABC):
    """Abstract base for belief update algorithms."""

    @abstractmethod
    def update(
        self,
        prior: BeliefDistribution,
        observation: Observation,
    ) -> BeliefDistribution:
        """Update belief with observation."""
        pass


class BayesianUpdater(BeliefUpdater):
    """Simple Bayesian belief updater."""

    def __init__(self, config: BeliefConfig):
        self.config = config

    def update(
        self,
        prior: BeliefDistribution,
        observation: Observation,
    ) -> BeliefDistribution:
        """Update belief using Bayes rule (Gaussian conjugate)."""
        if not isinstance(observation.value, (int, float)):
            # For non-numeric, just update confidence
            posterior = copy.deepcopy(prior)
            posterior.confidence = min(
                self.config.max_confidence,
                posterior.confidence * self.config.observation_confidence_boost,
            )
            posterior.last_updated = datetime.now()
            posterior.observation_count += 1
            return posterior

        # Gaussian conjugate update
        obs_value = float(observation.value)
        obs_variance = observation.noise_estimate ** 2 if observation.noise_estimate > 0 else self.config.measurement_noise

        # Precision-weighted combination
        prior_precision = 1.0 / prior.variance if prior.variance > 0 else 0.0
        obs_precision = 1.0 / obs_variance if obs_variance > 0 else 0.0

        # Adjust weights by confidence
        prior_precision *= prior.confidence * self.config.prior_weight
        obs_precision *= observation.confidence

        total_precision = prior_precision + obs_precision

        if total_precision > 0:
            posterior_mean = (
                prior_precision * prior.mean + obs_precision * obs_value
            ) / total_precision
            posterior_variance = 1.0 / total_precision
        else:
            posterior_mean = obs_value
            posterior_variance = obs_variance

        # Update confidence
        new_confidence = min(
            self.config.max_confidence,
            prior.confidence + (1 - prior.confidence) * observation.confidence * 0.2,
        )

        return BeliefDistribution(
            mean=posterior_mean,
            variance=posterior_variance,
            confidence=new_confidence,
            last_updated=datetime.now(),
            update_count=prior.update_count + 1,
            observation_count=prior.observation_count + 1,
        )


class KalmanUpdater(BeliefUpdater):
    """Kalman filter for belief updates."""

    def __init__(self, config: BeliefConfig):
        self.config = config

    def update(
        self,
        prior: BeliefDistribution,
        observation: Observation,
    ) -> BeliefDistribution:
        """Update belief using Kalman filter."""
        if not isinstance(observation.value, (int, float)):
            return prior

        # Prediction step (with process noise)
        predicted_mean = prior.mean
        predicted_variance = prior.variance + self.config.process_noise

        # Measurement
        obs_value = float(observation.value)
        obs_variance = observation.noise_estimate ** 2 if observation.noise_estimate > 0 else self.config.measurement_noise

        # Kalman gain
        kalman_gain = predicted_variance / (predicted_variance + obs_variance)

        # Update step
        posterior_mean = predicted_mean + kalman_gain * (obs_value - predicted_mean)
        posterior_variance = (1 - kalman_gain) * predicted_variance

        # Update confidence based on innovation (prediction error)
        innovation = abs(obs_value - predicted_mean)
        expected_innovation = math.sqrt(predicted_variance + obs_variance)

        if expected_innovation > 0:
            normalized_innovation = innovation / expected_innovation
            # High innovation = observation differs from prediction = less confident
            confidence_adjustment = max(0.5, 1.0 - normalized_innovation * 0.2)
        else:
            confidence_adjustment = 1.0

        new_confidence = min(
            self.config.max_confidence,
            prior.confidence * confidence_adjustment + 0.1 * observation.confidence,
        )

        return BeliefDistribution(
            mean=posterior_mean,
            variance=posterior_variance,
            confidence=new_confidence,
            last_updated=datetime.now(),
            update_count=prior.update_count + 1,
            observation_count=prior.observation_count + 1,
        )


class BeliefStateUpdater:
    """
    Converts observations into beliefs.

    Implements:
    - Bayesian updates
    - State estimation (Kalman filtering)
    - Noise filtering
    - Confidence propagation
    """

    def __init__(self, config: Optional[BeliefConfig] = None):
        self.config = config or BeliefConfig()

        # Initialize updaters
        if self.config.use_kalman_filter:
            self._updater = KalmanUpdater(self.config)
        else:
            self._updater = BayesianUpdater(self.config)

        self._belief_state = BeliefState()
        self._pending_observations: dict[str, list[Observation]] = {}

    @property
    def belief_state(self) -> BeliefState:
        """Get current belief state."""
        return self._belief_state

    def initialize_belief(
        self,
        variable_name: str,
        initial_mean: float = 0.0,
        initial_variance: float = 1.0,
        initial_confidence: float = 0.5,
    ) -> None:
        """Initialize belief for a variable."""
        self._belief_state.set_belief(
            variable_name,
            BeliefDistribution(
                mean=initial_mean,
                variance=initial_variance,
                confidence=initial_confidence,
            ),
        )

    def update(self, observation: Observation) -> BeliefDistribution:
        """
        Update belief with a single observation.

        Args:
            observation: New observation

        Returns:
            Updated belief distribution
        """
        variable_name = observation.variable_name

        # Get or create prior
        prior = self._belief_state.get_belief(variable_name)
        if prior is None:
            prior = BeliefDistribution(
                mean=float(observation.value) if isinstance(observation.value, (int, float)) else 0.0,
                variance=1.0,
                confidence=0.3,
            )

        # Check if confirmation required
        if self.config.require_confirmation_above > 0:
            if observation.confidence < self.config.require_confirmation_above:
                # Store for potential confirmation
                if variable_name not in self._pending_observations:
                    self._pending_observations[variable_name] = []
                self._pending_observations[variable_name].append(observation)

                # Check if we have enough confirming observations
                pending = self._pending_observations[variable_name]
                if len(pending) >= 2:
                    # Use aggregated observation
                    observation = self._aggregate_pending(pending)
                    self._pending_observations[variable_name] = []
                else:
                    return prior  # Wait for confirmation

        # Perform update
        posterior = self._updater.update(prior, observation)

        # Store updated belief
        self._belief_state.set_belief(variable_name, posterior)

        return posterior

    def update_batch(self, observations: list[Observation]) -> BeliefState:
        """
        Update beliefs with multiple observations.

        Args:
            observations: List of observations

        Returns:
            Updated belief state
        """
        for obs in observations:
            self.update(obs)

        return self._belief_state

    def propagate_time(self, steps: int = 1) -> None:
        """
        Propagate beliefs forward in time without observations.

        Increases uncertainty for variables without recent observations.
        """
        for variable_name, belief in self._belief_state.beliefs.items():
            # Increase variance (uncertainty grows over time)
            belief.variance += self.config.process_noise * steps

            # Decay confidence
            belief.confidence *= self.config.confidence_decay_rate ** steps
            belief.confidence = max(self.config.min_confidence, belief.confidence)

            belief.update_count += steps

        self._belief_state.step += steps
        self._belief_state.timestamp = datetime.now()

    def get_state_estimate(self) -> dict[str, float]:
        """Get point estimates for all variables."""
        return self._belief_state.get_point_estimates()

    def get_uncertainty_report(self) -> dict[str, dict[str, float]]:
        """Get uncertainty report for all variables."""
        report = {}
        for name, belief in self._belief_state.beliefs.items():
            report[name] = {
                "mean": belief.mean,
                "std": belief.std,
                "confidence": belief.confidence,
                "uncertainty": belief.uncertainty,
                "observations": belief.observation_count,
            }
        return report

    def should_observe(self, variable_name: str) -> bool:
        """
        Check if a variable should be observed (high uncertainty).

        Args:
            variable_name: Variable to check

        Returns:
            True if observation is recommended
        """
        belief = self._belief_state.get_belief(variable_name)

        if belief is None:
            return True  # No belief yet, should observe

        return belief.uncertainty > self.config.high_uncertainty_threshold

    def get_observation_priorities(self) -> list[tuple[str, float]]:
        """
        Get variables prioritized by observation need.

        Returns:
            List of (variable_name, priority) sorted by priority
        """
        priorities = []

        for name, belief in self._belief_state.beliefs.items():
            # Priority based on uncertainty and time since last observation
            priority = belief.uncertainty

            # Boost priority for high-variance beliefs
            if belief.variance > 1.0:
                priority *= 1.5

            # Boost priority for low observation count
            if belief.observation_count < 5:
                priority *= 1.2

            priorities.append((name, priority))

        priorities.sort(key=lambda x: x[1], reverse=True)
        return priorities

    def _aggregate_pending(self, observations: list[Observation]) -> Observation:
        """Aggregate pending observations."""
        if not observations:
            raise ValueError("No observations to aggregate")

        # Weighted average
        total_weight = sum(o.confidence for o in observations)
        if total_weight == 0:
            return observations[-1]

        weighted_value = sum(
            float(o.value) * o.confidence
            for o in observations
            if isinstance(o.value, (int, float))
        ) / total_weight

        avg_confidence = total_weight / len(observations)

        return Observation(
            variable_name=observations[0].variable_name,
            value=weighted_value,
            confidence=min(0.95, avg_confidence * 1.2),  # Boost for confirmation
            source="aggregated",
        )

    def reset(self) -> None:
        """Reset belief state."""
        self._belief_state = BeliefState()
        self._pending_observations.clear()


class ParticleBeliefUpdater:
    """
    Particle filter for non-Gaussian belief updates.

    Useful for multi-modal distributions or non-linear dynamics.
    """

    def __init__(
        self,
        n_particles: int = 100,
        config: Optional[BeliefConfig] = None,
    ):
        self.n_particles = n_particles
        self.config = config or BeliefConfig()
        self._particles: dict[str, list[float]] = {}
        self._weights: dict[str, list[float]] = {}

    def initialize(self, variable_name: str, initial_distribution: Callable[[], float]) -> None:
        """Initialize particles from a distribution."""
        self._particles[variable_name] = [
            initial_distribution() for _ in range(self.n_particles)
        ]
        self._weights[variable_name] = [1.0 / self.n_particles] * self.n_particles

    def update(self, observation: Observation) -> BeliefDistribution:
        """Update particles with observation."""
        variable_name = observation.variable_name

        if variable_name not in self._particles:
            # Initialize with observation
            import random
            obs_std = observation.noise_estimate if observation.noise_estimate > 0 else 0.1
            self._particles[variable_name] = [
                random.gauss(float(observation.value), obs_std)
                for _ in range(self.n_particles)
            ]
            self._weights[variable_name] = [1.0 / self.n_particles] * self.n_particles

        particles = self._particles[variable_name]
        weights = self._weights[variable_name]

        # Update weights based on likelihood
        obs_value = float(observation.value)
        obs_variance = observation.noise_estimate ** 2 if observation.noise_estimate > 0 else 0.01

        new_weights = []
        for p, w in zip(particles, weights):
            likelihood = math.exp(-((p - obs_value) ** 2) / (2 * obs_variance))
            new_weights.append(w * likelihood)

        # Normalize weights
        total = sum(new_weights)
        if total > 0:
            new_weights = [w / total for w in new_weights]
        else:
            new_weights = [1.0 / self.n_particles] * self.n_particles

        self._weights[variable_name] = new_weights

        # Resample if effective sample size is low
        ess = 1.0 / sum(w ** 2 for w in new_weights)
        if ess < self.n_particles / 2:
            self._resample(variable_name)

        # Compute belief distribution from particles
        mean = sum(p * w for p, w in zip(particles, new_weights))
        variance = sum(w * (p - mean) ** 2 for p, w in zip(particles, new_weights))

        return BeliefDistribution(
            mean=mean,
            variance=max(0.001, variance),
            confidence=observation.confidence,
            last_updated=datetime.now(),
        )

    def _resample(self, variable_name: str) -> None:
        """Resample particles based on weights."""
        import random

        particles = self._particles[variable_name]
        weights = self._weights[variable_name]

        # Systematic resampling
        new_particles = []
        cumsum = [sum(weights[:i+1]) for i in range(len(weights))]
        step = 1.0 / self.n_particles
        start = random.uniform(0, step)

        j = 0
        for i in range(self.n_particles):
            target = start + i * step
            while cumsum[j] < target:
                j += 1
            new_particles.append(particles[j])

        self._particles[variable_name] = new_particles
        self._weights[variable_name] = [1.0 / self.n_particles] * self.n_particles
