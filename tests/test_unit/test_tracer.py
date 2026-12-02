"""Unit tests for models of tracers."""

import numpy as np

from miemu.fluxomics_data.tracer import Tracer, TracerExperiment
from miemu.forward_simulation import calculate_tracer_mid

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


def _experiment(purity, ratio=1.0, positions=(1, 2)):
    tracer = Tracer(
        isotope="T",
        compound="A",
        labelled_atom_positions=set(positions),
        atom_mdv=[0.0] * len(positions) + [1.0],
        purity=purity,
    )
    return TracerExperiment(
        experiment_id="e", tracers={"T": tracer}, tracer_ratios={"T": ratio}
    )


class TestTracerPurity:
    """Purity is per labelled atom (binomial), as in FreeFlux."""

    def test_two_labelled_atoms(self):
        """[1,2-13C]A at 90% purity: M+0..M+2 = 0.01, 0.18, 0.81."""
        mid = calculate_tracer_mid("A", {1, 2}, _experiment(0.9))
        np.testing.assert_allclose(mid, [0.01, 0.18, 0.81], atol=1e-12)

    def test_emu_covering_one_labelled_atom(self):
        """An EMU that sees only one labelled atom: 0.1, 0.9."""
        mid = calculate_tracer_mid("A", {2, 3}, _experiment(0.9, positions=(1, 2)))
        np.testing.assert_allclose(mid, [0.1, 0.9, 0.0], atol=1e-12)

    def test_mixed_with_unlabelled_substrate(self):
        """50% tracer + 50% unlabelled substrate."""
        mid = calculate_tracer_mid("A", {1, 2}, _experiment(0.9, ratio=0.5))
        np.testing.assert_allclose(
            mid, [0.5 + 0.5 * 0.01, 0.5 * 0.18, 0.5 * 0.81], atol=1e-12
        )

    def test_full_purity_is_unchanged(self):
        """Purity 1 gives a delta at M+k, as before."""
        mid = calculate_tracer_mid("A", {1, 2, 3}, _experiment(1.0, positions=(1, 2, 3)))
        np.testing.assert_allclose(mid, [0, 0, 0, 1], atol=1e-12)
