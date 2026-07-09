# MIEMU — Minimum Implementation of Elementary Metabolite Unit Algorithm

A clean, educational implementation of the EMU framework for
<sup>13</sup>C metabolic flux analysis (MFA), based on:

> Antoniewicz, M. R., Kelleher, J. K., et al. (2007).
> *Elementary Metabolite Units (EMU): A Novel Framework for Modeling
> Isotopic Distributions.* doi:10.1016/j.ymben.2006.09.001

## Features

- **EMU network decomposition** — BFS-based decomposition from a target
  EMU through the metabolic network, with support for symmetric
  metabolites (equivalent EMUs).
- **Forward simulation** (fluxes → MIDs) — solves the EMU steady-state
  mass balance `A·x = B·y` for each EMU size, cascading solved MIDs
  from smaller to larger sizes. Uses SymPy for symbolic matrix
  construction (inspectable) converted to NumPy for numerical solving.
- **Pydantic v2 data model** — validated, typed models for compounds,
  reactions, tracers, measurements, and the reaction network.
- **CSV/JSON I/O** — load datasets from CSV files and export/import as
  JSON.

## What's not yet implemented

- Inverse fitting (MIDs → fluxes) — in progress
- Natural isotope abundance correction
- MS/MS measurement handling
- Linear EMU lumping
- Confidence intervals and chi² test
- INST (time-resolved) MFA

See [`review.md`](review.md) for a detailed gap analysis vs FreeFlux,
a strategic recommendation, reusable test cases, a roadmap, and a JAX
investigation.

## Installation

```bash
# Clone and install with uv (recommended)
uv sync

# Or with pip
pip install -e ".[development]"
```

Requires Python ≥ 3.12. Dependencies: NumPy, Pandas, SymPy, SciPy,
Pydantic ≥ 2.0.

## Quick start

```python
from pathlib import Path
from miemu.data_preparation import load_dataset_from_csv
from miemu.fluxomics_data.emu import EMU
from miemu.emu_algorithm import decompose_network
from miemu.forward_simulation import forward_simulation

# 1. Load a dataset from CSV
DATA_DIR = Path("data/tca_cycle")
ds = load_dataset_from_csv(
    tracer_file=DATA_DIR / "tracers.csv",
    flux_measurement_file=DATA_DIR / "flux.csv",
    mid_measurement_file=DATA_DIR / "ms_measurements.csv",
    reaction_file=DATA_DIR / "reactions.csv",
)

# 2. Decompose the network from a target EMU
target = EMU(id="Glu_12345", compound="Glu", atom_number_input="12345")
emumap = decompose_network(
    target, ds.reaction_network,
    equivalent_emus={
        "Suc": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
        "Fum": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
    },
)

# 3. Simulate MIDs from fluxes
solutions = forward_simulation(ds, emumap, "exp1")
print(solutions["Glu_12345"])
# [0.354, 0.271, 0.268, 0.077, 0.026, 0.004]
```

## Example data

| Directory | Model | Description |
|---|---|---|
| `data/test_data/` | Simple 5-reaction network | Basic test with 2 tracer experiments |
| `data/tca_cycle/` | TCA cycle (7 reactions) | FreeFlux toy model with symmetric metabolites (Suc, Fum) |
| `data/iso-model/` | Iso-model | Larger model with experimental data |

Each directory contains: `reactions.csv`, `tracers.csv`, `flux.csv`,
`ms_measurements.csv`, `model.json`, and `mid_simulations.csv` (stored
forward simulation output for regression testing).

## Tests

```bash
python -m pytest
```

54 tests covering: data loading, EMU decomposition, forward simulation
(end-to-end), MDV math (normalization, convolution, fractional labeling),
and stored-solution regression checks.

## Project structure

```
miemu/
├── data_preparation.py        # CSV/JSON input parsing
├── emu_algorithm.py            # EMU network decomposition (BFS)
├── forward_simulation.py       # Fluxes → MIDs (A⁻¹BY cascade)
├── inverse_fitting.py          # MIDs → fluxes (in progress)
└── fluxomics_data/             # Pydantic v2 data models
    ├── compound.py
    ├── reaction.py
    ├── reaction_network.py
    ├── emu.py                  # EMU, EMUReaction, EMUMap
    ├── tracer.py               # Tracer, TracerExperiment
    ├── flux_measurement.py
    ├── mid_measurement.py
    └── fluxomics_dataset.py
```
