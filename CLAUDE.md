# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Agentic-Core is an MD-based Autonomous AI Agency framework with Enhanced Memory Protocols (EMP). It provides a complete, implementation-ready architecture for building robust, auditable, and scalable autonomous AI agents.

## Build & Development Commands

```bash
# Install package in development mode
pip install -e .

# Install with all framework integrations
pip install -e ".[all]"

# Install specific framework support
pip install -e ".[langgraph]"
pip install -e ".[autogen]"
pip install -e ".[crewai]"

# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run single test file
pytest tests/test_memory.py -v

# Run with coverage
pytest --cov=agentic_core tests/

# Type checking
mypy src/agentic_core

# Linting
ruff check src/

# Formatting
black src/
```

## Architecture

### Module Structure

```
src/agentic_core/
├── core/           # MDP Decision Framework (Policy, Reward)
├── memory/         # Enhanced Memory Protocol (Encoder, Salience, Retrieval, Decay)
├── environment/    # Environment Modeling (State, Observer, Belief)
├── value/          # EMV/Utility/Risk (Calculator, Utility Functions, Risk Model)
├── learning/       # Learning & Adaptation (Update Engine, Failure Analysis)
├── governance/     # Audit & Safety (Constraints, Decision Trace, Constitution)
├── advanced/       # Elite-Level (Multi-Agent, Simulator, Red Team)
└── integrations/   # Framework Adapters (LangGraph, AutoGen, CrewAI)
```

### Key Design Patterns

1. **Markov Decision Process (MDP)**: All agent decisions follow the MDP framework defined in `core/mdp_spec.yaml`

2. **Enhanced Memory Protocol (EMP)**: Memory system uses typed memories (episodic, semantic, strategic, constraint, procedural) with salience scoring, decay, and compression

3. **Constraint Enforcement**: Hard constraints are enforced deterministically via `ConstraintEngine`. Constraints are NOT suggestions.

4. **Immutable Registry**: Critical constraints, safety rules, and ethical boundaries are stored in `memory/immutable_memory_registry.yaml` and cannot be modified

5. **Audit Trail**: All decisions are logged to `decision_trace_log.jsonl` for compliance and debugging

### Module Dependencies Flow

```
Environment → Observer → Belief State
                            ↓
Memory Retrieval ← Salience Engine
        ↓
    Policy ← Reward Model ← EMV Calculator
        ↓
Constraint Engine → Action Execution
        ↓
Learning Engine ← Failure Analyzer
```

## Working with the Codebase

### Adding New Constraints

Register constraints in `ConstraintEngine`:
```python
from agentic_core.governance.constraint_enforcement_engine import (
    ConstraintEngine, ConstraintDefinition, ConstraintType, EnforcementAction
)

engine = ConstraintEngine()
engine.register_constraint(ConstraintDefinition(
    id="my-constraint",
    name="description",
    constraint_type=ConstraintType.HARD,
    condition=lambda state, action, ctx: your_check(state, action),
    enforcement_action=EnforcementAction.BLOCK,
))
```

### Creating Memories

Use `MemoryEncoder` for consistent memory creation:
```python
from agentic_core.memory.memory_encoder import MemoryEncoder, MemoryType

encoder = MemoryEncoder()
memory = encoder.encode_episodic(
    event_description="What happened",
    state_before={...},
    action="action_taken",
    state_after={...},
    outcome={...},
)
```

### EMV Calculations

Define outcomes and compute expected value:
```python
from agentic_core.value.emv_calculator import EMVCalculator, Outcome

calc = EMVCalculator()
outcomes = [
    Outcome(name="success", value=100, probability=0.7),
    Outcome(name="failure", value=-50, probability=0.3),
]
emv, details = calc.compute_emv(outcomes)
```

### Framework Integration

Use adapters for LangGraph, AutoGen, or CrewAI:
```python
# LangGraph
from agentic_core.integrations.langgraph_adapter import LangGraphAdapter
adapter = LangGraphAdapter()
graph = adapter.create_agentic_graph()

# AutoGen
from agentic_core.integrations.autogen_adapter import AutoGenAdapter
adapter = AutoGenAdapter()
agent = adapter.create_agentic_assistant(name="agent", ...)

# CrewAI
from agentic_core.integrations.crewai_adapter import create_agentic_crew
crew = create_agentic_crew(agents_config=[...], tasks_config=[...])
```

## Configuration Files

- `core/mdp_spec.yaml` - MDP state/action space definitions
- `memory/memory_schema.json` - Memory object schema (JSON Schema)
- `memory/immutable_memory_registry.yaml` - Safety constraints and ethical boundaries
- `environment/environment_variable_registry.yaml` - Environment variable definitions
- `governance/agent_constitution.md` - Human-readable agent charter

## Testing Approach

- Unit tests for each module in `tests/`
- Use `RedTeamPartition` for adversarial testing
- Use `ScenarioSimulator` for counterfactual testing
- All constraint violations should be logged and tested
