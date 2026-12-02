"""Tests for the inverse fitting (MIDs → fluxes) pipeline.

Tests the full round-trip: forward simulate MIDs from known fluxes,
then inverse-fit to recover the fluxes.  Uses the TCA cycle model
where the self-consistency test should achieve objective ≈ 0.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from miemu import EMU, FluxomicsDataset, decompose_network, forward_simulation, load_dataset
from miemu.data_preparation import parse_reaction_table
from miemu.fluxomics_data.flux_measurement import FluxMeasurement
from miemu.fluxomics_data.mid_measurement import MIDMeasurement, MIDMeasurementComponent
from miemu.inverse_fitting import (
    FitResults,
    _collect_measured_fluxes,
    _collect_measured_mids,
    _simulated_flux,
    build_stoichiometric_matrix,
    estimate_covariance,
    fit_fluxes,
    identify_balanced_compounds,
    reverse_reaction_pairs,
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


# ---------------------------------------------------------------------------
# Balanced compounds and reverse reactions
# ---------------------------------------------------------------------------


def _network(equations):
    table = pd.DataFrame(
        {"rxn_id": [f"r{i}" for i in range(len(equations))], "rxn_eqn": equations}
    )
    return parse_reaction_table(table, "net")


class TestBalancedCompounds:
    """External compounds must not be forced to steady state."""

    def test_reversible_uptake_substrate_is_external(self):
        """Aext in 'Aext <-> A' is a substrate, not a balanced compound."""
        network = _network(
            ["Aext(abc) <-> A(abc)", "A(abc) -> B(abc)", "B(abc) -> Bext(abc)"]
        )
        assert identify_balanced_compounds(network) == ["A", "B"]

    def test_iso_model_cofactors_are_external(self):
        """H and J only occur in reversible v5; balancing them forced net v5 = 0."""
        network = load_dataset("data/iso-model").reaction_network
        assert identify_balanced_compounds(network) == [
            "B", "C", "D", "E", "F", "G", "I"
        ]

    @pytest.mark.parametrize("experiment", ["exp1", "exp2", "exp3", "exp4", "exp5"])
    def test_iso_model_true_fluxes_are_balanced(self, experiment):
        """flux.csv looked unbalanced (~7e-5) only because H/J were balanced."""
        ds = load_dataset("data/iso-model")
        S, _, rxn_ids = build_stoichiometric_matrix(ds.reaction_network)
        true = {
            fm.reaction_id: fm.measured_flux
            for fm in ds.flux_measurements
            if fm.experiment_id == experiment
        }
        v = np.array([true.get(rid, 0.0) for rid in rxn_ids])
        assert np.linalg.norm(S @ v) < 1e-6

    def test_reverse_pairs_ignore_hand_written_rev(self):
        """iso-model 'v1_rev: B -> Aout' is not the reverse of 'v1: A -> B'."""
        pairs = reverse_reaction_pairs(load_dataset("data/iso-model").reaction_network)
        assert "v1" not in pairs
        assert pairs["v2"] == "v2_rev"

    def test_explicit_balanced_compounds(self, dataset):
        """A user-supplied list overrides the automatic detection."""
        S, balanced, _ = build_stoichiometric_matrix(
            dataset.reaction_network, ["OAA", "Cit"]
        )
        assert balanced == ["OAA", "Cit"]
        assert S.shape[0] == 2

    def test_unknown_balanced_compound_raises(self, dataset):
        """A typo in balanced_compounds is an error, not an empty row."""
        with pytest.raises(ValueError, match="do not appear"):
            build_stoichiometric_matrix(dataset.reaction_network, ["Nope"])


# ---------------------------------------------------------------------------
# Measurement handling
# ---------------------------------------------------------------------------


def _flux_measurement(reaction_id, value, replicate=1, error=0.1):
    return FluxMeasurement(
        experiment_id="exp1",
        reaction_id=reaction_id,
        replicate=replicate,
        measured_flux=value,
        measurement_error=error,
    )


def _mid_measurement(fragment_id, values, replicate=1, sd=0.001, ids=None):
    ids = ids if ids is not None else range(len(values))
    return MIDMeasurement(
        experiment_id="exp1",
        compound_id=fragment_id.rpartition("_")[0],
        fragment_id=fragment_id,
        replicate=replicate,
        measured_components=[
            MIDMeasurementComponent(
                mass_isotopomer_id=str(i),
                measured_intensity=float(v),
                measured_std_dev=sd,
            )
            for i, v in zip(ids, values, strict=True)
        ],
    )


def _collect_fluxes(ds):
    _, _, rxn_ids = build_stoichiometric_matrix(ds.reaction_network)
    return _collect_measured_fluxes(
        ds, "exp1", rxn_ids, reverse_reaction_pairs(ds.reaction_network)
    )


def _quick_fit(ds, gt_fluxes, targets=TARGET_EMUS, **kwargs):
    return fit_fluxes(
        ds,
        target_emus=targets,
        equivalent_emus=EQUIVALENT_EMUS,
        experiment_id="exp1",
        ini_fluxes=gt_fluxes,
        compute_covariance=False,
        **kwargs,
    )


class TestFluxMeasurements:
    """Measured fluxes: net for reversible reactions, all replicates kept."""

    def test_reversible_measurement_is_net(self, dataset):
        """A lone measurement of v6 is compared with v6 - v6_rev."""
        ds = dataset.model_copy(
            update={"flux_measurements": [_flux_measurement("v6", 5.0)]}
        )
        (f,) = _collect_fluxes(ds)
        assert f.reverse_id == "v6_rev"
        assert _simulated_flux(f, {"v6": 12.5, "v6_rev": 7.5}) == 5.0

    def test_forward_and_reverse_both_measured_are_totals(self, dataset):
        """tca_cycle/flux.csv lists v6=12.5 and v6_rev=7.5: both are totals."""
        fluxes = _collect_fluxes(dataset)
        assert {f.reaction_id for f in fluxes} >= {"v6", "v6_rev"}
        assert all(f.reverse_id is None for f in fluxes)

    def test_replicates_are_all_kept(self, dataset):
        """Two replicates of v1 give two residuals, not last-one-wins."""
        ds = dataset.model_copy(
            update={
                "flux_measurements": [
                    _flux_measurement("v1", 9.0, replicate=1),
                    _flux_measurement("v1", 11.0, replicate=2),
                ]
            }
        )
        assert sorted(f.value for f in _collect_fluxes(ds)) == [9.0, 11.0]

    def test_unknown_reaction_warns(self, dataset, caplog):
        """A measurement of a reaction not in the network is reported."""
        ds = dataset.model_copy(
            update={"flux_measurements": [_flux_measurement("vX", 1.0)]}
        )
        with caplog.at_level(logging.WARNING, logger="miemu.inverse_fitting"):
            assert _collect_fluxes(ds) == []
        assert "vX" in caplog.text

    def test_net_measurement_fit(self, fitted_dataset, gt_fluxes):
        """Adding the true net v6 (= 5) keeps the true fluxes as the optimum.

        Under the old forward-only comparison, 5 was compared with the
        forward flux 12.5, and because the MIDs barely constrain the v6
        exchange flux the optimizer silently moved to v6 = 5, v6_rev = 0
        (objective still ~0) instead of the true 12.5 / 7.5.
        """
        ds = fitted_dataset.model_copy(
            update={
                "flux_measurements": fitted_dataset.flux_measurements
                + [_flux_measurement("v6", 5.0)]
            }
        )
        result = _quick_fit(ds, gt_fluxes)
        assert result.opt_objective < 1e-3
        net_v6 = result.opt_fluxes["v6"] - result.opt_fluxes["v6_rev"]
        assert net_v6 == pytest.approx(5.0, rel=1e-3)
        assert result.opt_fluxes["v6"] == pytest.approx(12.5, rel=0.01)
        assert result.opt_fluxes["v6_rev"] == pytest.approx(7.5, rel=0.01)


class TestMIDMeasurements:
    """Measured MIDs: replicates kept, shape checked, nothing silently dropped."""

    def test_replicates_each_contribute(self, fitted_dataset, simulated_mids, gt_fluxes):
        """Two replicates true +/- d: optimum stays at truth, objective sums both.

        With sd = 0.001 and d = (+0.002, -0.002, 0, ...) each replicate adds
        8 at the truth, so the joint minimum is 16.  Keeping only one
        replicate (the old behaviour) would give a minimum of at most 8.
        """
        truth = simulated_mids["Glu_12345"]
        d = np.zeros_like(truth)
        d[:2] = [0.002, -0.002]
        others = [m for m in fitted_dataset.mid_measurements if m.fragment_id != "Glu_12345"]
        ds = fitted_dataset.model_copy(
            update={
                "mid_measurements": others
                + [
                    _mid_measurement("Glu_12345", truth + d, replicate=1),
                    _mid_measurement("Glu_12345", truth - d, replicate=2),
                ]
            }
        )
        assert len(_collect_measured_mids(ds, "exp1")) == len(TARGET_EMUS) + 1

        result = _quick_fit(ds, gt_fluxes)
        assert result.opt_objective == pytest.approx(16.0, abs=0.5)
        for rid, true_val in gt_fluxes.items():
            assert result.opt_fluxes[rid] == pytest.approx(true_val, rel=0.01)

    def test_wrong_length_raises(self, fitted_dataset, gt_fluxes):
        """A 3-value MID cannot be compared with a 6-value Glu_12345 MID."""
        ds = fitted_dataset.model_copy(
            update={"mid_measurements": [_mid_measurement("Glu_12345", [0.5, 0.3, 0.2])]}
        )
        with pytest.raises(ValueError, match="has 3 mass isotopomers"):
            _quick_fit(ds, gt_fluxes, targets=[TARGET_EMUS[0]])

    def test_missing_isotopomer_raises(self, fitted_dataset, gt_fluxes):
        """M+0, M+1, M+3 (no M+2) would be misaligned by position."""
        ds = fitted_dataset.model_copy(
            update={
                "mid_measurements": [
                    _mid_measurement("AKG_23", [0.5, 0.3, 0.2], ids=[0, 1, 3])
                ]
            }
        )
        with pytest.raises(ValueError, match="none missing"):
            _quick_fit(ds, gt_fluxes, targets=[("AKG_23", "AKG", "23")])

    def test_duplicate_replicate_raises(self, fitted_dataset, gt_fluxes):
        """The same fragment and replicate twice (bypassing validation)."""
        m = _mid_measurement("AKG_23", [0.5, 0.3, 0.2])
        ds = fitted_dataset.model_copy(update={"mid_measurements": [m, m]})
        with pytest.raises(ValueError, match="Duplicate MID measurement"):
            _quick_fit(ds, gt_fluxes, targets=[("AKG_23", "AKG", "23")])

    def test_unused_measurements_warn(self, fitted_dataset, gt_fluxes, caplog):
        """Measured fragments outside target_emus are reported, not dropped silently."""
        with caplog.at_level(logging.WARNING, logger="miemu.inverse_fitting"):
            _quick_fit(fitted_dataset, gt_fluxes, targets=[TARGET_EMUS[0]], max_iters=5)
        assert "ignored because they are not in target_emus" in caplog.text
        for fragment in ("Glu_123", "AKG_23", "Cit_12345"):
            assert fragment in caplog.text

    def test_unmeasured_target_warns(self, fitted_dataset, gt_fluxes, caplog):
        """A target EMU without a measurement is reported."""
        ds = fitted_dataset.model_copy(
            update={
                "mid_measurements": [
                    m for m in fitted_dataset.mid_measurements
                    if m.fragment_id == "Glu_12345"
                ]
            }
        )
        with caplog.at_level(logging.WARNING, logger="miemu.inverse_fitting"):
            _quick_fit(ds, gt_fluxes, targets=TARGET_EMUS[:2], max_iters=5)
        assert "have no MID measurement" in caplog.text
        assert "Glu_123" in caplog.text

    def test_target_not_produced_raises(self, fitted_dataset, gt_fluxes):
        """A substrate EMU cannot be simulated; fail before optimizing."""
        with pytest.raises(ValueError, match="not produced by any reaction"):
            _quick_fit(fitted_dataset, gt_fluxes, targets=[("AcCoA_12", "AcCoA", "12")])
