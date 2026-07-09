"""Unit tests for models of tracers."""

from miemu.fluxomics_data.tracer import Tracer, TracerExperiment

EXAMPLE_TRACER_INPUT = {
    "isotope": "[1,2-13C]glucose",
    "compound": "A",
    "labelled_atom_positions": [2],
    "atom_mdv": [0, 1],
    "purity": 0.95,
}
EXAMPLE_TRACER_EXPERIMENT_INPUT = {
    "experiment_id": "e1",
    "tracers": {"[1,2-13C]glucose": EXAMPLE_TRACER_INPUT},
    "tracer_ratios": {"[1,2-13C]glucose": 1.0},
}


def test_tracer():
    """Test good case of loading a tracer."""
    Tracer.model_validate(EXAMPLE_TRACER_INPUT)


def test_tracer_experiment():
    """Test good case of loading a tracer_experiment."""
    TracerExperiment.model_validate(EXAMPLE_TRACER_EXPERIMENT_INPUT)
