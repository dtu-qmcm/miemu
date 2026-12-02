"""Unit tests for EMU atom-position handling, including compounds >= 10 atoms."""

import numpy as np
import pandas as pd
import pytest

from miemu import EMU, decompose_network, forward_simulation
from miemu.data_preparation import parse_reaction_table
from miemu.emu_algorithm import _find_matchable_atoms
from miemu.fluxomics_data.emu import (
    EMUReaction,
    format_atom_positions,
    parse_atom_positions,
)
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset
from miemu.fluxomics_data.tracer import Tracer, TracerExperiment


class TestAtomPositionStrings:
    """Compact ('123') and comma-separated ('1,2,10') formats."""

    @pytest.mark.parametrize(
        "text, expected",
        [("123", (1, 2, 3)), ("2", (2,)), ("1,2,10", (1, 2, 10)), ("11,", (11,))],
    )
    def test_parse(self, text, expected):
        """Both formats parse to 1-indexed positions."""
        assert parse_atom_positions(text) == expected

    @pytest.mark.parametrize("text", ["10", "11", "", "1a", "1,,2", "0,1", "2,2"])
    def test_parse_invalid(self, text):
        """'10'/'11' in compact form would mean atoms 1,0 / 1,1 - must raise."""
        with pytest.raises(ValueError):
            parse_atom_positions(text)

    @pytest.mark.parametrize(
        "positions, expected",
        [([3, 1, 2], "123"), ([10, 2, 1], "1,2,10"), ([9], "9"), ([11], "11,")],
    )
    def test_format(self, positions, expected):
        """Positions are sorted numerically; commas only when needed."""
        assert format_atom_positions(positions) == expected

    @pytest.mark.parametrize("positions", [[12, 3, 10, 1], [11], [7], [2, 1]])
    def test_round_trip(self, positions):
        """format -> parse returns the sorted positions."""
        assert parse_atom_positions(format_atom_positions(positions)) == tuple(
            sorted(positions)
        )

    def test_emu_size_with_large_positions(self):
        """EMU size counts atoms, not characters."""
        emu = EMU(id="Trp_1,2,10", compound="Trp", atom_number_input="1,2,10")
        assert emu.atom_number == (1, 2, 10)
        assert emu.size == 3

    def test_emu_reaction_balance_with_large_positions(self):
        """The EMU balance check parses atom strings instead of counting chars."""
        EMUReaction(
            reaction_id="r",
            emu_stoichiometry={"A_10,11": -1, "B_12": 1},
        )

    def test_find_matchable_atoms_sorts_numerically(self):
        """Atom 11 sorts after atom 2 (string sort would put '11' first)."""
        assert _find_matchable_atoms("abcdefghijk", "bk") == "2,11"
        assert _find_matchable_atoms("abcd", "bc") == "23"
        assert _find_matchable_atoms("abcd", "xy") == ""


@pytest.mark.parametrize(
    "target_atoms, precursor_id, expected",
    [
        ("12", "B_10,11", [0.0, 1.0, 0.0]),  # C atoms 1-2 = A atoms 10-11
        ("2", "B_11,", [0.0, 1.0]),  # C atom 2 = A atom 11 alone
        ("1", "B_10,", [1.0, 0.0]),  # C atom 1 = A atom 10 (unlabelled)
    ],
)
def test_forward_simulation_through_eleven_atom_compound(
    target_atoms, precursor_id, expected
):
    """Label on atom 11 of an 11-atom substrate reaches the product EMU.

    A(abcdefghijk) -> B(abcdefghijk) -> C(jk) + D(abcdefghi), with
    [11-13C]A.  Before positions >= 10 were supported these EMUs were
    encoded ambiguously (e.g. '1011') and simulated wrongly.
    """
    table = pd.DataFrame(
        {
            "rxn_id": ["r1", "r2"],
            "rxn_eqn": [
                "A(abcdefghijk) -> B(abcdefghijk)",
                "B(abcdefghijk) -> C(jk) + D(abcdefghi)",
            ],
        }
    )
    tracer = Tracer(
        isotope="[11-13C]A",
        compound="A",
        labelled_atom_positions={11},
        atom_mdv=[0, 1],
    )
    dataset = FluxomicsDataset(
        reaction_network=parse_reaction_table(table, "big"),
        tracers=[tracer],
        tracer_experiments={
            "e": TracerExperiment(
                experiment_id="e",
                tracers={tracer.isotope: tracer},
                tracer_ratios={tracer.isotope: 1.0},
            )
        },
        flux_measurements=[],
        mid_measurements=[],
    )
    target_id = f"C_{target_atoms}"
    target = EMU(id=target_id, compound="C", atom_number_input=target_atoms)
    emumap = decompose_network(target, dataset.reaction_network)
    assert precursor_id in {e.id for e in emumap.emu_set}

    solutions = forward_simulation(dataset, emumap, "e", fluxes={"r1": 1.0, "r2": 1.0})
    np.testing.assert_allclose(solutions[target_id], expected, atol=1e-12)
