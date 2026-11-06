"""Test the JAX stationary simulation against the numpy forward simulation."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from miemu.data_preparation import build_reaction_network, load_dataset_from_csv
from miemu.emu_algorithm import decompose_network
from miemu.emu_network import build_emu_network, split_emu_id
from miemu.fluxomics_data.compound import Compound
from miemu.fluxomics_data.emu import EMU
from miemu.fluxomics_data.reaction import Reaction
from miemu.fluxomics_data.reaction_network import ReactionNetwork
from miemu.forward_simulation import (
    calculate_tracer_mid,
    forward_simulation,
    map_reaction_rates,
)
from miemu.stationary import get_mid, simulate_stationary

DATA_DIR = Path(__file__).parent / ".." / ".." / "data"
CASES = {
    "test_data": (["F_123", "D_123"], ["exp1", "exp2"]),
    "iso-model": (
        ["B_123", "C_123", "D_1", "E_12", "G_12", "I_12"],
        ["exp1", "exp2", "exp3", "exp4"],
    ),
}


def _load(name):
    directory = DATA_DIR / name
    return load_dataset_from_csv(
        tracer_file=directory / "tracers.csv",
        flux_measurement_file=directory / "flux.csv",
        mid_measurement_file=directory / "ms_measurements.csv",
        reaction_file=directory / "reactions.csv",
    )


def _tracer_input_mid(experiment):
    def input_mid(compound, atoms):
        if compound in experiment.get_compounds():
            return calculate_tracer_mid(compound, set(atoms), experiment)
        return np.eye(len(atoms) + 1)[0]

    return input_mid


def _flux_array(dataset, experiment_id, emu_network):
    rates = {
        str(k): v for k, v in map_reaction_rates(dataset, experiment_id).items()
    }
    return jnp.array([rates[r] for r in emu_network.reactions])


@pytest.mark.parametrize(
    "name, experiment_id",
    [(name, e) for name, (_, exps) in CASES.items() for e in exps],
)
def test_matches_numpy_forward_simulation(name, experiment_id):
    """Test that every EMU the numpy simulation solves has the same MID."""
    dataset = _load(name)
    targets, _ = CASES[name]
    experiment = dataset.tracer_experiments[experiment_id]
    emu_network = build_emu_network(
        dataset.reaction_network, targets, _tracer_input_mid(experiment)
    )
    fluxes = _flux_array(dataset, experiment_id, emu_network)
    mids = jax.jit(simulate_stationary, static_argnums=0)(emu_network, fluxes)
    n_compared = 0
    for target in targets:
        compound, atoms = split_emu_id(target)
        emu = EMU(
            id=target,
            compound=compound,
            atom_number_input="".join(map(str, atoms)),
        )
        emu_map = decompose_network(emu, dataset.reaction_network)
        expected = forward_simulation(dataset, emu_map, experiment_id)
        for emu_id, mid in expected.items():
            assert np.allclose(
                get_mid(emu_network, mids, emu_id), mid, atol=1e-10
            ), emu_id
            n_compared += 1
    assert n_compared >= len(targets)


def test_two_reactions_from_one_source():
    """Test an EMU fed from the same source EMU by two reactions.

    R3 makes E from atom 1 of B, and R4 makes two E, one from atom 1 of B and
    one from atom 2 of C, so E_1 = (v3 B_1 + v4 B_1 + v4 C_2) / (v3 + 2 v4).
    The numpy simulation keeps only one of the B_1 inflows, because
    `EMUMap.create_emu_stoichiometry_matrix` overwrites a matrix cell that
    two reactions share.
    """
    dataset = _load("test_data")
    experiment = dataset.tracer_experiments["exp2"]
    emu_network = build_emu_network(
        dataset.reaction_network, ["E_1"], _tracer_input_mid(experiment)
    )
    fluxes = _flux_array(dataset, "exp2", emu_network)
    mids = simulate_stationary(emu_network, fluxes)
    v3, v4 = (fluxes[emu_network.reactions.index(r)] for r in ("R3", "R4"))
    b_1, c_2 = (get_mid(emu_network, mids, e) for e in ("B_1", "C_2"))
    expected = (v3 * b_1 + v4 * b_1 + v4 * c_2) / (v3 + 2 * v4)
    assert np.allclose(get_mid(emu_network, mids, "E_1"), expected)


def test_rows_sum_to_one():
    """Test that every simulated MID is a distribution."""
    dataset = _load("iso-model")
    targets, _ = CASES["iso-model"]
    experiment = dataset.tracer_experiments["exp1"]
    emu_network = build_emu_network(
        dataset.reaction_network, targets, _tracer_input_mid(experiment)
    )
    mids = simulate_stationary(
        emu_network, _flux_array(dataset, "exp1", emu_network)
    )
    for block in mids:
        assert np.allclose(block.sum(axis=1), 1.0)
        assert np.all(block > -1e-12)


def test_gradient_matches_finite_differences():
    """Test the gradient of a simulated MID with respect to the fluxes."""
    dataset = _load("iso-model")
    targets, _ = CASES["iso-model"]
    experiment = dataset.tracer_experiments["exp1"]
    emu_network = build_emu_network(
        dataset.reaction_network, targets, _tracer_input_mid(experiment)
    )
    fluxes = _flux_array(dataset, "exp1", emu_network)

    def m2_of_e(v):
        return get_mid(
            emu_network, simulate_stationary(emu_network, v), "E_12"
        )[2]

    gradient = jax.grad(m2_of_e)(fluxes)
    h = 1e-7
    finite = [
        (m2_of_e(fluxes.at[i].add(h)) - m2_of_e(fluxes.at[i].add(-h))) / (2 * h)
        for i in range(len(fluxes))
    ]
    assert np.allclose(gradient, finite, rtol=1e-5, atol=1e-9)
    assert np.any(gradient != 0)


def test_inputs_are_not_simulated():
    """Test that a compound named as an input keeps its given MID."""
    dataset = _load("iso-model")
    experiment = dataset.tracer_experiments["exp1"]
    emu_network = build_emu_network(
        dataset.reaction_network,
        ["C_123"],
        _tracer_input_mid(experiment),
        inputs={"B"},
    )
    assert "B_123" in emu_network.input_emus
    assert "B_123" not in emu_network.emus


def test_symmetric_molecules_are_rejected():
    """Test that EMU reactions of symmetric molecules raise an error."""
    reactions = {
        Reaction(
            id="v1",
            stoichiometry_input={
                "A": {"abcd": -1.0},
                "S": {"abcd": 0.5, "dcba": 0.5},
            },
            reversible=False,
        ),
        Reaction(
            id="v2",
            stoichiometry_input={"S": {"abcd": -1.0}, "B": {"abcd": 1.0}},
            reversible=False,
        ),
    }
    network = ReactionNetwork(
        id="symmetric",
        reactions=reactions,
        compounds={Compound(id=c) for c in "ASB"},
    )
    with pytest.raises(NotImplementedError):
        build_emu_network(
            network,
            targets=["B_12"],
            input_mid=lambda compound, atoms: np.eye(len(atoms) + 1)[0],
        )


def test_split_emu_id():
    """Test splitting EMU ids whose compound contains underscores."""
    assert split_emu_id("PYR_in_123") == ("PYR_in", (1, 2, 3))
    with pytest.raises(ValueError):
        split_emu_id("PYR_in")


def test_network_from_equations():
    """Test a network built from equations whose compound ids have underscores."""
    network = build_reaction_network(
        {
            "v1": "glc_e(abc) -> glc_c(abc)",
            "v2": "glc_c(abc) <-> g6p_c(cba)",
        },
        "underscores",
    )
    assert {r.id for r in network.reactions} == {"v1", "v2", "v2_rev"}
    emu_network = build_emu_network(
        network,
        ["g6p_c_1"],
        input_mid=lambda compound, atoms: np.array([0.0, 1.0]),
    )
    assert emu_network.emus == ("g6p_c_1", "glc_c_3")
