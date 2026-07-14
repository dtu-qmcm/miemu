"""Tests for the inverse fitting (MIDs → fluxes) pipeline.

Tests the full round-trip: forward simulate MIDs from known fluxes,
then inverse-fit to recover the fluxes.  Uses the TCA cycle model
where the self-consistency test should achieve objective ≈ 0.
"""

import warnings

import numpy as np
import pytest

from miemu import EMU, FluxomicsDataset, decompose_network, forward_simulation, load_dataset
from miemu.fluxomics_data.mid_measurement import MIDMeasurement, MIDMeasurementComponent
from miemu.inverse_fitting import (
    FitResults,
    build_stoichiometric_matrix,
    estimate_covariance,
    fit_fluxes,
    identify_balanced_compounds,
)

warnings.filterwarnings("ignore")

DATA_DIR = "data/tca_cycle"
EQUIVALENT_EMUS = {
    "Suc": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
    "Fum": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
}
TARGET_EMUS = [
    ("Glu_12345", "Glu", "12345"),
    ("Glu_123", "Glu", "123"),
    ("AKG_23", "AKG", "23"),
    ("Cit_12345", "Cit", "12345"),
]


@pytest.fixture(scope="module")
def dataset():
    """Load the TCA cycle dataset."""
    return load_dataset(DATA_DIR)


@pytest.fixture(scope="module")
def gt_fluxes(dataset):
    """Ground-truth fluxes for exp1."""
    return {
        fm.reaction_id: fm.measured_flux
        for fm in dataset.flux_measurements
        if fm.experiment_id == "exp1"
    }


@pytest.fixture(scope="module")
def simulated_mids(dataset, gt_fluxes):
    """Forward-simulate MIDs from true fluxes (self-consistency setup)."""
    mids = {}
    for emu_id, compound, atoms in TARGET_EMUS:
        target = EMU(id=emu_id, compound=compound, atom_number_input=atoms)
        emumap = decompose_network(
            target, dataset.reaction_network, equivalent_emus=EQUIVALENT_EMUS
        )
        solutions = forward_simulation(dataset, emumap, "exp1", fluxes=gt_fluxes)
        mids[emu_id] = solutions[emu_id]
    return mids


@pytest.fixture(scope="module")
def fitted_dataset(dataset, simulated_mids):
    """Dataset with simulated MIDs replacing measurements, only v1 measured."""
    ds = FluxomicsDataset(
        reaction_network=dataset.reaction_network,
        tracers=dataset.tracers,
        tracer_experiments=dataset.tracer_experiments,
        flux_measurements=[
            fm for fm in dataset.flux_measurements
            if fm.experiment_id == "exp1" and fm.reaction_id == "v1"
        ],
        mid_measurements=[
            MIDMeasurement(
                experiment_id="exp1",
                compound_id=emu_id.rpartition("_")[0],
                fragment_id=emu_id,
                measured_components=[
                    MIDMeasurementComponent(
                        mass_isotopomer_id=str(mi),
                        measured_intensity=float(val),
                        measured_std_dev=0.001,
                    )
                    for mi, val in enumerate(mid_vec)
                ],
            )
            for emu_id, mid_vec in simulated_mids.items()
        ],
    )
    return ds


@pytest.fixture(scope="module")
def fit_result(fitted_dataset, gt_fluxes):
    """Run inverse fitting with 5 starts."""
    return fit_fluxes(
        fitted_dataset,
        target_emus=TARGET_EMUS,
        equivalent_emus=EQUIVALENT_EMUS,
        experiment_id="exp1",
        fit_measured_fluxes=True,
        ini_fluxes=gt_fluxes,
        n_starts=5,
        random_seed=42,
        tol=1e-6,
        max_iters=400,
    )


# ---------------------------------------------------------------------------
# Stoichiometric matrix tests
# ---------------------------------------------------------------------------


class TestStoichiometricMatrix:
    """Test stoichiometric matrix construction."""

    def test_balanced_compounds(self, dataset):
        """Balanced compounds should be OAA, Cit, AKG, Suc, Fum."""
        balanced = identify_balanced_compounds(dataset.reaction_network)
        assert set(balanced) == {"OAA", "Cit", "AKG", "Suc", "Fum"}

    def test_matrix_shape(self, dataset):
        """S should be 5 balanced × 8 reactions."""
        S, balanced, rxn_ids = build_stoichiometric_matrix(dataset.reaction_network)
        assert S.shape == (5, 8)
        assert len(balanced) == 5
        assert len(rxn_ids) == 8

    def test_steady_state(self, dataset, gt_fluxes):
        """S @ v should be ~0 at steady state."""
        S, _, rxn_ids = build_stoichiometric_matrix(dataset.reaction_network)
        v = np.array([gt_fluxes.get(rid, 0) for rid in rxn_ids])
        residual = S @ v
        assert np.allclose(residual, 0, atol=1e-10)


# ---------------------------------------------------------------------------
# Inverse fitting tests
# ---------------------------------------------------------------------------


class TestInverseFitting:
    """Test that inverse fitting recovers known fluxes."""

    def test_fit_succeeds(self, fit_result):
        """Fitting should report success."""
        assert fit_result.success

    def test_objective_near_zero(self, fit_result):
        """Self-consistency: objective should be ~0."""
        assert fit_result.opt_objective < 1e-3

    def test_fluxes_recovered(self, fit_result, gt_fluxes):
        """Fitted fluxes should match true fluxes within 1%."""
        for rid, true_val in gt_fluxes.items():
            fitted_val = fit_result.opt_fluxes.get(rid)
            assert fitted_val is not None, f"Missing flux {rid}"
            if abs(true_val) > 0.01:
                rel_err = abs(fitted_val - true_val) / abs(true_val)
                assert rel_err < 0.01, (
                    f"{rid}: fitted={fitted_val}, true={true_val}, "
                    f"err={rel_err:.2%}"
                )

    def test_returns_fluxes_for_all_reactions(self, fit_result, gt_fluxes):
        """All reactions should have a fitted value."""
        for rid in gt_fluxes:
            assert rid in fit_result.opt_fluxes

    def test_n_free_fluxes(self, fit_result):
        """Should have 3 free fluxes (8 reactions - 5 balanced)."""
        assert fit_result.n_free_fluxes == 3


# ---------------------------------------------------------------------------
# Multi-start tests
# ---------------------------------------------------------------------------


class TestMultiStart:
    """Test multi-start optimization."""

    def test_all_objectives_recorded(self, fit_result):
        """5 starts should produce 5 objectives."""
        assert fit_result.all_objectives is not None
        assert len(fit_result.all_objectives) == 5

    def test_is_global_optimum(self, fit_result):
        """All starts converge to ~0 → likely global optimum."""
        assert fit_result.is_global_optimum() is True

    def test_best_is_lowest(self, fit_result):
        """Best objective should be the minimum of all starts."""
        assert fit_result.opt_objective == min(fit_result.all_objectives)


# ---------------------------------------------------------------------------
# Covariance tests
# ---------------------------------------------------------------------------


class TestCovariance:
    """Test covariance matrix estimation."""

    def test_covariance_exists(self, fit_result):
        """Covariance matrix should be computed."""
        assert fit_result.covariance_matrix is not None

    def test_covariance_shape(self, fit_result):
        """Covariance should be 8×8 (one per reaction)."""
        assert fit_result.covariance_matrix.shape == (8, 8)

    def test_positive_diagonal(self, fit_result):
        """Diagonal (variances) should be non-negative."""
        diag = np.diag(fit_result.covariance_matrix)
        assert np.all(diag >= 0)

    def test_flux_std_positive(self, fit_result):
        """Standard deviation should be positive for v1."""
        sd = fit_result.flux_std("v1")
        assert sd is not None
        assert sd > 0

    def test_confidence_interval_contains_true(self, fit_result, gt_fluxes):
        """95% CI should contain the true flux for well-identified fluxes."""
        for rid in ["v1", "v2"]:
            ci = fit_result.flux_confidence_interval(rid)
            assert ci is not None
            lo, hi = ci
            true_val = gt_fluxes[rid]
            assert lo <= true_val <= hi, (
                f"{rid}: true={true_val} not in CI=[{lo}, {hi}]"
            )

    def test_symmetric(self, fit_result):
        """Covariance matrix should be symmetric."""
        cov = fit_result.covariance_matrix
        assert np.allclose(cov, cov.T, atol=1e-10)
