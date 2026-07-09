"""Integration tests for the simple 5-reaction test_data model.

This model has 5 reactions (R1-R5, with R2 reversible) and 2 tracer
experiments. The flux_solution.csv file contains the simulated MIDs from
a known-good run of forward_simulation.

The tests verify:
1. Data loads correctly from CSV
2. EMU decomposition produces the expected structure
3. Forward simulation produces MIDs that match the stored solution
4. The simulation is deterministic (same input → same output)

This is the end-to-end test: CSV → dataset → decomposition → simulation →
mid_simulations.csv comparison.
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
DATA_DIR = HERE / ".." / ".." / "data" / "test_data"
FLUX_FILE = DATA_DIR / "flux.csv"
MID_FILE = DATA_DIR / "ms_measurements.csv"
REACTION_FILE = DATA_DIR / "reactions.csv"
TRACER_FILE = DATA_DIR / "tracers.csv"
SOLUTION_FILE = DATA_DIR / "mid_simulations.csv"


@pytest.fixture(scope="module")
def dataset():
    """Load the test_data dataset."""
    return load_dataset_from_csv(
        tracer_file=TRACER_FILE,
        flux_measurement_file=FLUX_FILE,
        mid_measurement_file=MID_FILE,
        reaction_file=REACTION_FILE,
    )


@pytest.fixture(scope="module")
def stored_solution():
    """Load the stored mid_simulations.csv for comparison."""
    return pd.read_csv(SOLUTION_FILE)


@pytest.fixture(scope="module")
def emumap(dataset):
    """Decompose the network from the F_123 target EMU."""
    target = EMU(id="F_123", compound="F", atom_number_input="123")
    return decompose_network(target, dataset.reaction_network)


# ---------------------------------------------------------------------------
# Data loading tests
# ---------------------------------------------------------------------------


class TestDataLoading:
    """Test that the test_data loads correctly."""

    def test_dataset_loads(self, dataset):
        """Dataset should load without errors."""
        assert dataset is not None

    def test_reactions_loaded(self, dataset):
        """Should have 6 reactions (R1-R5 + R2_rev)."""
        reaction_ids = {r.id for r in dataset.reaction_network.reactions}
        assert "R1" in reaction_ids
        assert "R2" in reaction_ids
        assert "R2_rev" in reaction_ids
        assert "R3" in reaction_ids
        assert "R4" in reaction_ids
        assert "R5" in reaction_ids

    def test_tracer_experiments_loaded(self, dataset):
        """Should have 2 experiments (exp1, exp2)."""
        assert "exp1" in dataset.tracer_experiments
        assert "exp2" in dataset.tracer_experiments

    def test_flux_measurements_complete(self, dataset):
        """All 6 reactions should have flux measurements for each experiment."""
        for exp_id in ["exp1", "exp2"]:
            exp_fluxes = [
                m for m in dataset.flux_measurements if m.experiment_id == exp_id
            ]
            assert len(exp_fluxes) == 6


# ---------------------------------------------------------------------------
# Decomposition tests
# ---------------------------------------------------------------------------


class TestDecomposition:
    """Test EMU decomposition of the simple model."""

    def test_decomposition_sizes(self, emumap):
        """F_123 decomposition should span sizes 1, 2, and 3."""
        assert sorted(emumap.emu_map.keys()) == [1, 2, 3]

    def test_size3_has_expected_reactions(self, emumap):
        """Size 3 should include R1, R2, R5 (the abc-preserving reactions)."""
        reaction_ids = {r.reaction_id for r in emumap.emu_map[3]}
        assert "R1" in reaction_ids
        assert "R2" in reaction_ids
        assert "R5" in reaction_ids

    def test_f_123_in_emu_set(self, emumap):
        """F_123 should be in the EMU set."""
        emu_ids = {e.id for e in emumap.emu_set}
        assert "F_123" in emu_ids


# ---------------------------------------------------------------------------
# Forward simulation tests (end-to-end)
# ---------------------------------------------------------------------------


class TestForwardSimulation:
    """Test that forward_simulation matches the stored mid_simulations.csv.

    This is the end-to-end test: decompose → simulate → compare against
    the stored solution.
    """

    def _get_solution_mid(self, stored_solution, exp_id, emu_id):
        """Extract a single EMU's MID from the stored solution DataFrame."""
        rows = stored_solution[
            (stored_solution["experiment_id"] == exp_id)
            & (stored_solution["emu_id"] == emu_id)
        ].sort_values("mass_isotopomer")
        return rows["simulated_mid"].values

    def test_exp1_f_123_matches_stored(self, dataset, emumap, stored_solution):
        """exp1 F_123 simulated MID should match the stored solution."""
        solutions = forward_simulation(dataset, emumap, "exp1")
        simulated = solutions["F_123"]
        stored = self._get_solution_mid(stored_solution, "exp1", "F_123")
        np.testing.assert_allclose(simulated, stored, atol=1e-10)

    def test_exp2_f_123_matches_stored(self, dataset, emumap, stored_solution):
        """exp2 F_123 simulated MID should match the stored solution."""
        solutions = forward_simulation(dataset, emumap, "exp2")
        simulated = solutions["F_123"]
        stored = self._get_solution_mid(stored_solution, "exp2", "F_123")
        np.testing.assert_allclose(simulated, stored, atol=1e-10)

    def test_all_emus_match_stored(self, dataset, emumap, stored_solution):
        """All simulated EMU MIDs should match the stored solution."""
        for exp_id in ["exp1", "exp2"]:
            solutions = forward_simulation(dataset, emumap, exp_id)
            for emu_id, mid in solutions.items():
                stored = self._get_solution_mid(stored_solution, exp_id, emu_id)
                assert len(stored) == len(mid), (
                    f"Length mismatch for {exp_id}/{emu_id}: "
                    f"{len(mid)} vs {len(stored)}"
                )
                np.testing.assert_allclose(mid, stored, atol=1e-10)

    def test_simulation_is_deterministic(self, dataset, emumap):
        """Running the simulation twice should give identical results."""
        sol1 = forward_simulation(dataset, emumap, "exp1")
        sol2 = forward_simulation(dataset, emumap, "exp1")
        for emu_id in sol1:
            np.testing.assert_array_equal(sol1[emu_id], sol2[emu_id])


# ---------------------------------------------------------------------------
# MID sanity checks
# ---------------------------------------------------------------------------


class TestMidSanity:
    """Sanity checks on simulated MIDs."""

    def test_all_mids_sum_to_one(self, dataset, emumap):
        """Every simulated MID should sum to 1."""
        for exp_id in ["exp1", "exp2"]:
            solutions = forward_simulation(dataset, emumap, exp_id)
            for emu_id, mid in solutions.items():
                assert abs(mid.sum() - 1.0) < 1e-10, (
                    f"{exp_id}/{emu_id} MID sums to {mid.sum()}"
                )

    def test_all_mids_non_negative(self, dataset, emumap):
        """Every MID value should be non-negative."""
        for exp_id in ["exp1", "exp2"]:
            solutions = forward_simulation(dataset, emumap, exp_id)
            for emu_id, mid in solutions.items():
                assert np.all(mid >= -1e-10), (
                    f"{exp_id}/{emu_id} has negative values: {mid}"
                )

    def test_exp1_f_123_labeling_pattern(self, dataset, emumap):
        """exp1 uses [2-13C]A tracer (100% at position 2).

        F_123 inherits the label through two paths:
        - R2: B<->D (D gets B's MID directly, M+1 dominant)
        - R4: B+C->D (C was produced from B via R3, so the label
          appears in both B_23 and C_1, giving M+2 after convolution)

        Result: F_123 is a mix of M+1 (~44%) and M+2 (~56%), with M+0
        near zero (only R2_rev brings in unlabeled D).
        """
        solutions = forward_simulation(dataset, emumap, "exp1")
        f123 = solutions["F_123"]
        # M+0 should be very small (only R2_rev dilution)
        assert f123[0] < 0.01, f"M+0 = {f123[0]}, expected < 0.01"
        # Mass should be split between M+1 and M+2
        assert f123[1] > 0.3, f"M+1 = {f123[1]}, expected > 0.3"
        assert f123[2] > 0.3, f"M+2 = {f123[2]}, expected > 0.3"
        # M+1 + M+2 should dominate
        assert f123[1] + f123[2] > 0.9, (
            f"M+1+M+2 = {f123[1] + f123[2]}, expected > 0.9"
        )

    def test_exp2_f_123_has_m0_and_m2(self, dataset, emumap):
        """exp2 uses [1,2-13C]A (95%) + unlabeled (5%), so F_123 has M+0 and M+2.

        The tracer labels positions 1,2 of A. F_123 inherits through the
        cascade, with M+2 dominant and some M+0 from the unlabeled fraction
        and R2_rev dilution.
        """
        solutions = forward_simulation(dataset, emumap, "exp2")
        f123 = solutions["F_123"]
        # M+2 should be significant
        assert f123[2] > 0.2, f"M+2 = {f123[2]}, expected > 0.2"
        # M+0 should also be significant
        assert f123[0] > 0.2, f"M+0 = {f123[0]}, expected > 0.2"
