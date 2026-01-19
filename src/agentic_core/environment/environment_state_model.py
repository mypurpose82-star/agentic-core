"""
Environment State Model - Canonical environment state definition

This module defines the external state vector including observable variables,
latent variables, noise assumptions, and update frequency.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Generic, Optional, TypeVar
import copy
import math


class VariableType(Enum):
    """Type of environment variable."""
    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    CATEGORICAL = "categorical"
    BINARY = "binary"
    VECTOR = "vector"
    EMBEDDING = "embedding"


class Volatility(Enum):
    """How quickly a variable changes."""
    STATIC = "static"  # Never changes
    SLOW = "slow"  # Changes rarely
    MODERATE = "moderate"  # Changes occasionally
    FAST = "fast"  # Changes frequently
    REAL_TIME = "real_time"  # Changes continuously


@dataclass
class StateVariable:
    """Definition of a single environment variable."""

    name: str
    var_type: VariableType
    description: str = ""

    # Value constraints
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[list[Any]] = None  # For categorical/discrete
    dimensions: Optional[int] = None  # For vector/embedding types

    # Dynamics
    volatility: Volatility = Volatility.MODERATE
    update_frequency: float = 1.0  # Updates per step

    # Reliability
    observable: bool = True  # Can be directly observed
    noise_level: float = 0.0  # Expected noise in observations
    reliability_score: float = 1.0  # How reliable observations are

    # Source
    source: str = "environment"  # environment, sensor, api, inference

    # Current value
    _value: Any = None
    _last_update: Optional[datetime] = None
    _confidence: float = 1.0

    @property
    def value(self) -> Any:
        """Get current value."""
        return self._value

    @value.setter
    def value(self, new_value: Any) -> None:
        """Set value with validation."""
        if not self._validate(new_value):
            raise ValueError(f"Invalid value {new_value} for variable {self.name}")
        self._value = new_value
        self._last_update = datetime.now()

    def _validate(self, value: Any) -> bool:
        """Validate value against constraints."""
        if value is None:
            return True

        if self.var_type == VariableType.CONTINUOUS:
            if not isinstance(value, (int, float)):
                return False
            if self.min_value is not None and value < self.min_value:
                return False
            if self.max_value is not None and value > self.max_value:
                return False

        elif self.var_type == VariableType.DISCRETE:
            if not isinstance(value, int):
                return False
            if self.min_value is not None and value < self.min_value:
                return False
            if self.max_value is not None and value > self.max_value:
                return False

        elif self.var_type == VariableType.CATEGORICAL:
            if self.allowed_values and value not in self.allowed_values:
                return False

        elif self.var_type == VariableType.BINARY:
            if value not in (0, 1, True, False):
                return False

        elif self.var_type in (VariableType.VECTOR, VariableType.EMBEDDING):
            if not isinstance(value, (list, tuple)):
                return False
            if self.dimensions and len(value) != self.dimensions:
                return False

        return True

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "name": self.name,
            "type": self.var_type.value,
            "value": self._value,
            "confidence": self._confidence,
            "last_update": self._last_update.isoformat() if self._last_update else None,
            "observable": self.observable,
            "volatility": self.volatility.value,
        }


@dataclass
class NoiseModel:
    """Model for observation noise."""

    noise_type: str = "gaussian"  # gaussian, uniform, categorical
    state_dependent: bool = False

    # Gaussian parameters
    mean: float = 0.0
    std: float = 0.1

    # Bounds for uniform noise
    min_noise: float = -0.1
    max_noise: float = 0.1

    def sample(self, state: Optional[Any] = None) -> float:
        """Sample noise from the model."""
        import random

        if self.noise_type == "gaussian":
            std = self.std
            if self.state_dependent and state is not None:
                # Scale std based on state magnitude
                std *= (1.0 + abs(float(state)) * 0.1)
            return random.gauss(self.mean, std)

        elif self.noise_type == "uniform":
            return random.uniform(self.min_noise, self.max_noise)

        return 0.0


class EnvironmentState:
    """
    Canonical environment state definition.

    This is the external state vector that the agent operates in.
    """

    def __init__(self):
        self._variables: dict[str, StateVariable] = {}
        self._noise_models: dict[str, NoiseModel] = {}
        self._state_history: list[dict[str, Any]] = []
        self._step: int = 0

    def register_variable(
        self,
        variable: StateVariable,
        noise_model: Optional[NoiseModel] = None,
    ) -> None:
        """Register a state variable."""
        self._variables[variable.name] = variable
        if noise_model:
            self._noise_models[variable.name] = noise_model

    def get_variable(self, name: str) -> Optional[StateVariable]:
        """Get a variable by name."""
        return self._variables.get(name)

    def set_value(self, name: str, value: Any, confidence: float = 1.0) -> None:
        """Set the value of a variable."""
        if name not in self._variables:
            raise KeyError(f"Unknown variable: {name}")
        self._variables[name].value = value
        self._variables[name]._confidence = confidence

    def get_value(self, name: str) -> Any:
        """Get the current value of a variable."""
        if name not in self._variables:
            raise KeyError(f"Unknown variable: {name}")
        return self._variables[name].value

    def get_observable_state(self) -> dict[str, Any]:
        """Get all observable variables."""
        return {
            name: var.value
            for name, var in self._variables.items()
            if var.observable
        }

    def get_full_state(self) -> dict[str, Any]:
        """Get complete state including latent variables."""
        return {name: var.value for name, var in self._variables.items()}

    def get_state_vector(self, variable_names: Optional[list[str]] = None) -> list[float]:
        """
        Get state as a flat vector.

        Args:
            variable_names: Specific variables to include (all if None)

        Returns:
            Flattened state vector
        """
        names = variable_names or list(self._variables.keys())
        vector = []

        for name in names:
            var = self._variables.get(name)
            if var is None:
                continue

            value = var.value
            if value is None:
                # Use default based on type
                if var.var_type in (VariableType.CONTINUOUS, VariableType.DISCRETE):
                    vector.append(0.0)
                elif var.var_type == VariableType.BINARY:
                    vector.append(0.0)
                elif var.var_type in (VariableType.VECTOR, VariableType.EMBEDDING):
                    vector.extend([0.0] * (var.dimensions or 1))
            elif var.var_type in (VariableType.VECTOR, VariableType.EMBEDDING):
                vector.extend([float(v) for v in value])
            else:
                vector.append(float(value))

        return vector

    def apply_noise(self, variable_name: str) -> Any:
        """Apply noise to a variable observation."""
        var = self._variables.get(variable_name)
        if var is None:
            return None

        noise_model = self._noise_models.get(variable_name)
        if noise_model is None:
            return var.value

        if var.var_type in (VariableType.CONTINUOUS, VariableType.DISCRETE):
            noise = noise_model.sample(var.value)
            noisy_value = var.value + noise
            if var.var_type == VariableType.DISCRETE:
                noisy_value = int(round(noisy_value))
            return noisy_value

        elif var.var_type in (VariableType.VECTOR, VariableType.EMBEDDING):
            return [v + noise_model.sample(v) for v in var.value]

        return var.value

    def step(self) -> None:
        """Advance state by one step."""
        self._step += 1

        # Record history
        self._state_history.append({
            "step": self._step,
            "state": self.get_full_state(),
            "timestamp": datetime.now().isoformat(),
        })

        # Trim history
        if len(self._state_history) > 1000:
            self._state_history = self._state_history[-500:]

    def get_state_at_step(self, step: int) -> Optional[dict[str, Any]]:
        """Get historical state at a specific step."""
        for record in self._state_history:
            if record["step"] == step:
                return record["state"]
        return None

    def clone(self) -> "EnvironmentState":
        """Create a deep copy of the state."""
        new_state = EnvironmentState()
        for name, var in self._variables.items():
            new_var = copy.deepcopy(var)
            noise_model = self._noise_models.get(name)
            new_state.register_variable(new_var, copy.deepcopy(noise_model) if noise_model else None)
        new_state._step = self._step
        return new_state

    def distance(self, other: "EnvironmentState") -> float:
        """Compute distance between two states."""
        v1 = self.get_state_vector()
        v2 = other.get_state_vector()

        if len(v1) != len(v2):
            return float("inf")

        return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "step": self._step,
            "variables": {name: var.to_dict() for name, var in self._variables.items()},
        }

    @property
    def observable_variables(self) -> list[str]:
        """Get names of observable variables."""
        return [name for name, var in self._variables.items() if var.observable]

    @property
    def latent_variables(self) -> list[str]:
        """Get names of latent (non-observable) variables."""
        return [name for name, var in self._variables.items() if not var.observable]


class DynamicEnvironmentState(EnvironmentState):
    """
    Environment state with dynamic transition model.

    Supports simulation and prediction of future states.
    """

    def __init__(self):
        super().__init__()
        self._transition_models: dict[str, Callable[[Any, Any], Any]] = {}
        self._external_influences: list[Callable[["DynamicEnvironmentState"], None]] = []

    def set_transition_model(
        self,
        variable_name: str,
        model: Callable[[Any, Any], Any],  # (current_value, action) -> next_value
    ) -> None:
        """Set transition model for a variable."""
        self._transition_models[variable_name] = model

    def add_external_influence(
        self,
        influence: Callable[["DynamicEnvironmentState"], None],
    ) -> None:
        """Add an external influence that affects state."""
        self._external_influences.append(influence)

    def transition(self, action: Any) -> "DynamicEnvironmentState":
        """
        Apply action and return new state.

        Args:
            action: Action to apply

        Returns:
            New state after transition
        """
        new_state = self.clone()

        # Apply transition models
        for name, model in self._transition_models.items():
            if name in new_state._variables:
                current = new_state.get_value(name)
                new_value = model(current, action)
                new_state.set_value(name, new_value)

        # Apply external influences
        for influence in self._external_influences:
            influence(new_state)

        new_state.step()
        return new_state

    def simulate(self, actions: list[Any]) -> list["DynamicEnvironmentState"]:
        """
        Simulate a sequence of actions.

        Args:
            actions: Sequence of actions

        Returns:
            List of states after each action
        """
        states = []
        current = self

        for action in actions:
            current = current.transition(action)
            states.append(current)

        return states
