# Agentic-Core

A complete, implementation-ready framework for building **MD-based Autonomous AI Agents** with **Enhanced Memory Protocols (EMP)** and **Environment Variable Modeling**.

## Overview

Agentic-Core provides the infrastructure for building robust, auditable, and scalable autonomous AI agents. It implements:

- **Markov Decision Process (MDP)** framework for coherent decision-making
- **Enhanced Memory Protocol (EMP)** for intelligent memory management
- **Environment Variable Modeling** for world state tracking
- **EMV/Utility/Risk** calculations for value-based decisions
- **Learning & Adaptation** for continuous improvement
- **Governance, Audit & Safety** for compliance and alignment

## Installation

```bash
# Basic installation
pip install agentic-core

# With framework integrations
pip install agentic-core[all]        # All frameworks
pip install agentic-core[langgraph]  # LangGraph only
pip install agentic-core[autogen]    # AutoGen only
pip install agentic-core[crewai]     # CrewAI only
```

## Quick Start

```python
from agentic_core import (
    Policy, PolicyConfig,
    MemoryEncoder,
    EMVCalculator, Outcome,
    ConstraintEngine,
)

# Initialize components
encoder = MemoryEncoder()
emv_calc = EMVCalculator()
constraints = ConstraintEngine()

# Create a memory
memory = encoder.encode_episodic(
    event_description="User requested data analysis",
    state_before={"task": None},
    action="accept_task",
    state_after={"task": "data_analysis"},
    outcome={"status": "started"},
)

# Calculate EMV for a decision
outcomes = [
    Outcome(name="success", value=100, probability=0.8),
    Outcome(name="partial", value=30, probability=0.15),
    Outcome(name="failure", value=-20, probability=0.05),
]
emv, details = emv_calc.compute_emv(outcomes)
print(f"Expected value: {emv:.2f}")

# Check constraints before action
allowed, violations = constraints.check_action(
    state={"risk_level": 0.3},
    action="proceed",
    context={}
)
```

## Architecture

### Core Modules

| Module | Purpose | Key Files |
|--------|---------|-----------|
| **Core** | MDP decision framework | `mdp_spec.yaml`, `policy_definition.py`, `reward_model.py` |
| **Memory** | Enhanced Memory Protocol | `memory_schema.json`, `memory_encoder.py`, `memory_salience_engine.py` |
| **Environment** | World state modeling | `environment_state_model.py`, `belief_state_updater.py` |
| **Value** | EMV and risk calculation | `emv_calculator.py`, `utility_function.py`, `risk_model.py` |
| **Learning** | Continuous improvement | `learning_update_engine.py`, `failure_analysis_module.py` |
| **Governance** | Audit and safety | `constraint_enforcement_engine.py`, `agent_constitution.md` |
| **Advanced** | Elite capabilities | `multi_agent_interface.py`, `scenario_simulator.py` |

### Agent Stack Levels

| Level | Components | Use Case |
|-------|------------|----------|
| **Minimal** | Core MDP, Basic Memory, Environment, EMV | Simple agents |
| **Competent** | + Salience, Retrieval, Belief, Utility, Risk | Production agents |
| **Strategic** | + Learning, Governance, Multi-agent | Autonomous systems |
| **Regulated** | + Full audit, Red team testing | Financial/Legal/Healthcare |

## Framework Integrations

### LangGraph

```python
from agentic_core.integrations.langgraph_adapter import LangGraphAdapter

adapter = LangGraphAdapter()
graph = adapter.create_agentic_graph()
compiled = graph.compile()
```

### AutoGen

```python
from agentic_core.integrations.autogen_adapter import AutoGenAdapter

adapter = AutoGenAdapter()
agent = adapter.create_agentic_assistant(
    name="analyst",
    system_message="You are a data analyst.",
    llm_config={"model": "gpt-4"},
)
```

### CrewAI

```python
from agentic_core.integrations.crewai_adapter import create_agentic_crew

crew = create_agentic_crew(
    agents_config=[
        {"role": "Researcher", "goal": "Find information", "backstory": "..."},
        {"role": "Writer", "goal": "Create content", "backstory": "..."},
    ],
    tasks_config=[
        {"description": "Research topic X", "agent": "Researcher"},
        {"description": "Write report", "agent": "Writer"},
    ],
)
result = crew.kickoff()
```

## Key Concepts

### Enhanced Memory Protocol (EMP)

Memories are typed and structured:

- **Episodic**: Specific events and experiences
- **Semantic**: Facts and knowledge
- **Strategic**: Plans and strategies
- **Constraint**: Rules and boundaries
- **Procedural**: How to do things

Each memory has:
- Confidence score
- Salience (priority)
- Decay profile
- Provenance tracking
- Associations to other memories

### Constraint Enforcement

Constraints are **not suggestions**. Hard constraints are enforced deterministically:

```python
# Hard constraint - will BLOCK action
ConstraintDefinition(
    id="safety-001",
    name="no_harmful_actions",
    constraint_type=ConstraintType.HARD,
    enforcement_action=EnforcementAction.BLOCK,
)

# Soft constraint - will PENALIZE but allow
ConstraintDefinition(
    id="efficiency-001",
    name="resource_limit",
    constraint_type=ConstraintType.SOFT,
    enforcement_action=EnforcementAction.PENALIZE,
    penalty=10.0,
)
```

### EMV-Based Decisions

Decisions are evaluated based on Expected Monetary Value:

```python
EMV = Σ(probability × value) for all outcomes
```

With adjustments for:
- Risk aversion (utility functions)
- Tail risk (CVaR)
- Time discounting
- Constraint penalties

## Configuration

### MDP Specification (`mdp_spec.yaml`)

Defines state space, action space, rewards, and constraints.

### Immutable Registry (`immutable_memory_registry.yaml`)

Contains non-erasable safety rules, ethical boundaries, and governance mandates.

### Agent Constitution (`agent_constitution.md`)

Human-readable charter defining mission, values, and boundaries.

## License

MIT License

## Contributing

See CONTRIBUTING.md for guidelines.
