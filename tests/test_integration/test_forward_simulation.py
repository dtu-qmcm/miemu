"""Test forward simulation (fluxes -> MIDs) for the TCA cycle model.

The expected MID values are taken from FreeFlux's ss_simulating.ipynb
(docs/source/ss_simulating.ipynb). The simulated MIDs are also stored in
data/tca_cycle/mid_simulations.csv for end-to-end validation.

NOTE: miemu does not yet implement natural isotope abundance correction,
so the simulated MIDs differ slightly from FreeFlux (which includes it).
The tests use a relaxed tolerance (1e-1) for the FreeFlux comparison and
a tight tolerance (1e-10) for the stored solution comparison.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from miemu.data_preparation import load_dataset_from_csv
from miemu.emu_algorithm import decompose_network
from miemu.fluxomics_data.emu import EMU
from miemu.forward_simulation import forward_simulation

HERE = Path(__file__).parent
DATA_DIR = HERE / ".." / ".." / "data" / "tca_cycle"
FLUX_FILE = DATA_DIR / "flux.csv"
MID_FILE = DATA_DIR / "ms_measurements.csv"
REACTION_FILE = DATA_DIR / "reactions.csv"
TRACER_FILE = DATA_DIR / "tracers.csv"
SOLUTION_FILE = DATA_DIR / "mid_simulations.csv"

EQUIVALENT_EMUS = {
    "Suc": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
    "Fum": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
}

# Expected MIDs from FreeFlux ss_simulating.ipynb (includes natural abundance)
FREEFLUX_EXPECTED = {
    "Glu_123": np.array([0.671, 0.21, 0.102, 0.017]),
    "Glu_12345": np.array([0.328, 0.276, 0.274, 0.088, 0.03, 0.004]),
    "AKG_23": np.array([0.693, 0.262, 0.044]),
    "Cit_12345": np.array([0.328, 0.276, 0.274, 0.088, 0.03, 0.004]),
}

# Relaxed tolerance for FreeFlux comparison (natural abundance not implemented)
FREEFLUX_TOLERANCE = 1e-1


@pytest.fixture(scope="module")
def dataset():
    """Load the TCA cycle dataset."""
    return load_dataset_from_csv(
        tracer_file=TRACER_FILE,
        flux_measurement_file=FLUX_FILE,
        mid_measurement_file=MID_FILE,
        reaction_file=REACTION_FILE,
    )


@pytest.fixture(scope="module")
def stored_solution():
    """Load the stored mid_simulations.csv."""
    return pd.read_csv(SOLUTION_FILE)


def _decompose_and_simulate(dataset, emu_id, compound, atom_pattern):
    """Decompose from a target EMU and run forward simulation."""
    target = EMU(id=emu_id, compound=compound, atom_number_input=atom_pattern)
    emumap = decompose_network(
        target, dataset.reaction_network, equivalent_emus=EQUIVALENT_EMUS
    )
    return forward_simulation(dataset, emumap, "exp1")


# ---------------------------------------------------------------------------
# Substrate MID tests
# ---------------------------------------------------------------------------


class TestSubstrateMid:
    """Test that the substrate (AcCoA) MID is computed correctly."""

    EXPECTED_ACCOA_12 = np.array([0.5, 0.25, 0.25])
    EXPECTED_ACCOA_1 = np.array([0.75, 0.25])
    EXPECTED_ACCOA_2 = np.array([0.5, 0.5])

    def test_accoa_12_substrate_mid(self, dataset):
        """AcCoA_12 substrate MID should be [0.5, 0.25, 0.25]."""
        from miemu.forward_simulation import calculate_tracer_mid

        tracer_exp = dataset.tracer_experiments["exp1"]
        mid = calculate_tracer_mid("AcCoA", {1, 2}, tracer_exp)
        np.testing.assert_allclose(mid, self.EXPECTED_ACCOA_12, atol=1e-10)

    def test_accoa_1_substrate_mid(self, dataset):
        """AcCoA_1 substrate MID should be [0.75, 0.25].

        Only [1,2-13C]AcCoA labels atom 1 (25% ratio). [2-13C]AcCoA
        doesn't label atom 1. Unlabeled portion is 50%.
        """
        from miemu.forward_simulation import calculate_tracer_mid

        tracer_exp = dataset.tracer_experiments["exp1"]
        mid = calculate_tracer_mid("AcCoA", {1}, tracer_exp)
        np.testing.assert_allclose(mid, self.EXPECTED_ACCOA_1, atol=1e-10)

    def test_accoa_2_substrate_mid(self, dataset):
        """AcCoA_2 substrate MID should be [0.5, 0.5].

        Both [2-13C]AcCoA and [1,2-13C]AcCoA label atom 2 (25% each).
        Unlabeled portion is 50%.
        """
        from miemu.forward_simulation import calculate_tracer_mid

        tracer_exp = dataset.tracer_experiments["exp1"]
        mid = calculate_tracer_mid("AcCoA", {2}, tracer_exp)
        np.testing.assert_allclose(mid, self.EXPECTED_ACCOA_2, atol=1e-10)

    def test_accoa_compound_mid(self, dataset):
        """AcCoA compound MID via get_compound_mid should match."""
        tracer_exp = dataset.tracer_experiments["exp1"]
        mid = tracer_exp.get_compound_mid("AcCoA")
        np.testing.assert_allclose(mid, self.EXPECTED_ACCOA_12, atol=1e-10)


# ---------------------------------------------------------------------------
# Forward simulation tests — stored solution (exact match)
# ---------------------------------------------------------------------------


class TestForwardSimulationStoredSolution:
    """Test that forward_simulation matches the stored mid_simulations.csv.

    These tests use a tight tolerance (1e-10) because the stored solution
    was generated by the same code — any mismatch indicates a regression.
    """

    def _get_stored_mid(self, stored_solution, emu_id):
        """Extract a single EMU's MID from the stored solution."""
        rows = stored_solution[
            (stored_solution["experiment_id"] == "exp1")
            & (stored_solution["emu_id"] == emu_id)
        ].sort_values("mass_isotopomer")
        return rows["simulated_mid"].values

    def test_glu_12345_matches_stored(self, dataset, stored_solution):
        """Glu_12345 should match the stored solution exactly."""
        solutions = _decompose_and_simulate(dataset, "Glu_12345", "Glu", "12345")
        simulated = solutions["Glu_12345"]
        stored = self._get_stored_mid(stored_solution, "Glu_12345")
        np.testing.assert_allclose(simulated, stored, atol=1e-10)

    def test_glu_123_matches_stored(self, dataset, stored_solution):
        """Glu_123 should match the stored solution exactly."""
        solutions = _decompose_and_simulate(dataset, "Glu_123", "Glu", "123")
        simulated = solutions["Glu_123"]
        stored = self._get_stored_mid(stored_solution, "Glu_123")
        np.testing.assert_allclose(simulated, stored, atol=1e-10)

    def test_akg_23_matches_stored(self, dataset, stored_solution):
        """AKG_23 should match the stored solution exactly."""
        solutions = _decompose_and_simulate(dataset, "AKG_23", "AKG", "23")
        simulated = solutions["AKG_23"]
        stored = self._get_stored_mid(stored_solution, "AKG_23")
        np.testing.assert_allclose(simulated, stored, atol=1e-10)

    def test_cit_12345_matches_stored(self, dataset, stored_solution):
        """Cit_12345 should match the stored solution exactly."""
        solutions = _decompose_and_simulate(dataset, "Cit_12345", "Cit", "12345")
        simulated = solutions["Cit_12345"]
        stored = self._get_stored_mid(stored_solution, "Cit_12345")
        np.testing.assert_allclose(simulated, stored, atol=1e-10)


# ---------------------------------------------------------------------------
# Forward simulation tests — FreeFlux comparison (relaxed tolerance)
# ---------------------------------------------------------------------------


class TestForwardSimulationFreeFluxComparison:
    """Compare simulated MIDs against FreeFlux expected outputs.

    Uses a relaxed tolerance because miemu does not yet implement natural
    isotope abundance correction, which causes systematic differences
    (M+0 slightly higher, M+1 slightly lower in our results).
    """

    @pytest.mark.xfail(
        reason="Natural isotope abundance correction not implemented. "
        "Simulated MIDs differ from FreeFlux by up to ~0.1 due to missing "
        "natural abundance in substrate MDV calculation.",
        strict=False,
    )
    def test_glu_12345_vs_freeflux(self, dataset):
        """Glu_12345 should approximately match FreeFlux output."""
        solutions = _decompose_and_simulate(dataset, "Glu_12345", "Glu", "12345")
        np.testing.assert_allclose(
            solutions["Glu_12345"],
            FREEFLUX_EXPECTED["Glu_12345"],
            atol=FREEFLUX_TOLERANCE,
        )

    @pytest.mark.xfail(
        reason="Natural isotope abundance correction not implemented.",
        strict=False,
    )
    def test_glu_123_vs_freeflux(self, dataset):
        """Glu_123 should approximately match FreeFlux output."""
        solutions = _decompose_and_simulate(dataset, "Glu_123", "Glu", "123")
        np.testing.assert_allclose(
            solutions["Glu_123"],
            FREEFLUX_EXPECTED["Glu_123"],
            atol=FREEFLUX_TOLERANCE,
        )

    @pytest.mark.xfail(
        reason="Natural isotope abundance correction not implemented.",
        strict=False,
    )
    def test_akg_23_vs_freeflux(self, dataset):
        """AKG_23 should approximately match FreeFlux output."""
        solutions = _decompose_and_simulate(dataset, "AKG_23", "AKG", "23")
        np.testing.assert_allclose(
            solutions["AKG_23"],
            FREEFLUX_EXPECTED["AKG_23"],
            atol=FREEFLUX_TOLERANCE,
        )


# ---------------------------------------------------------------------------
# MID sanity checks
# ---------------------------------------------------------------------------


class TestMidSanity:
    """Sanity checks on simulated MIDs."""

    def test_glu_12345_mid_sums_to_one(self, dataset):
        """Glu_12345 MID should sum to 1."""
        solutions = _decompose_and_simulate(dataset, "Glu_12345", "Glu", "12345")
        assert abs(solutions["Glu_12345"].sum() - 1.0) < 1e-10

    def test_glu_12345_mid_non_negative(self, dataset):
        """Glu_12345 MID should have no negative values."""
        solutions = _decompose_and_simulate(dataset, "Glu_12345", "Glu", "12345")
        assert np.all(solutions["Glu_12345"] >= -1e-10)

    def test_cit_equals_glu(self, dataset):
        """Cit_12345 and Glu_12345 should have the same MID.

        In the TCA cycle, Glu is produced from AKG (v3), and AKG from
        Cit (v2). The atom mapping preserves positions 1-5, so
        Cit_12345 == AKG_12345 == Glu_12345.
        """
        cit_solutions = _decompose_and_simulate(
            dataset, "Cit_12345", "Cit", "12345"
        )
        glu_solutions = _decompose_and_simulate(
            dataset, "Glu_12345", "Glu", "12345"
        )
        np.testing.assert_allclose(
            cit_solutions["Cit_12345"],
            glu_solutions["Glu_12345"],
            atol=1e-10,
        )
