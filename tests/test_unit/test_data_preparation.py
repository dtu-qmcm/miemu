"""Unit tests for CSV parsing in miemu.data_preparation."""

import pandas as pd
import pytest

from miemu.data_preparation import (
    extract_atom_pattern,
    parse_mid_measurements,
    parse_reaction_equation,
    parse_reaction_table,
)


class TestParseReactionEquation:
    """Reaction equations must parse exactly or fail loudly."""

    def test_underscores_in_compound_ids(self):
        """BiGG-style IDs with underscores are single compounds."""
        stoich, reversible = parse_reaction_equation("glc__D(abc) -> g6p_c(abc)")
        assert stoich == {"glc__D": {"abc": -1.0}, "g6p_c": {"abc": 1.0}}
        assert reversible is False

    def test_compound_ids_starting_with_digits(self):
        """'2pg' is a compound, not 2 x 'pg'."""
        stoich, _ = parse_reaction_equation("2pg(abc) <-> 13dpg(abc)")
        assert stoich == {"2pg": {"abc": -1.0}, "13dpg": {"abc": 1.0}}

    def test_coefficients(self):
        """Coefficients are separated by '*' or whitespace."""
        stoich, reversible = parse_reaction_equation(
            "0.5*Suc(abcd)+0.5*Suc(dcba) <-> 0.5*Fum(abcd) + 0.5 * Fum(dcba)"
        )
        assert stoich == {
            "Suc": {"abcd": -0.5, "dcba": -0.5},
            "Fum": {"abcd": 0.5, "dcba": 0.5},
        }
        assert reversible is True
        stoich, _ = parse_reaction_equation("2 A(ab) -> B(ab) + C(ab)")
        assert stoich["A"] == {"ab": -2.0}

    def test_spaces_before_atom_pattern(self):
        """'A (abc)' as used in data/test_data is accepted."""
        stoich, _ = parse_reaction_equation("B (abc) + C (de) -> D (bcd) + E (a) + E (e)")
        assert stoich == {
            "B": {"abc": -1.0},
            "C": {"de": -1.0},
            "D": {"bcd": 1.0},
            "E": {"a": 1.0, "e": 1.0},
        }

    def test_compounds_without_atoms(self):
        """'H()' and a bare 'J' both mean no tracked atoms."""
        stoich, _ = parse_reaction_equation("G(ab) + H() <-> J + I(ab)")
        assert stoich["H"] == {"": -1.0}
        assert stoich["J"] == {"": 1.0}

    def test_sink_reaction(self):
        """An empty right-hand side is a sink (outflow) reaction."""
        stoich, _ = parse_reaction_equation("B(abc) ->")
        assert stoich == {"B": {"abc": -1.0}}

    @pytest.mark.parametrize(
        "equation",
        ["A(abc) -> B$(abc)", "A(abc) -> B(ab(c))", "A(abc) -> B-C(abc)"],
    )
    def test_unparseable_term_raises(self, equation):
        """Terms that are not '[coef*]Compound(atoms)' raise ValueError."""
        with pytest.raises(ValueError, match="Cannot parse term"):
            parse_reaction_equation(equation)

    def test_missing_direction_raises(self):
        """An equation without '->' or '<->' raises ValueError."""
        with pytest.raises(ValueError, match="direction"):
            parse_reaction_equation("A(abc) = B(abc)")


def test_parse_reaction_table_with_underscores():
    """Reversible reactions with underscore IDs get a correct _rev partner."""
    table = pd.DataFrame(
        {"rxn_id": ["PGI"], "rxn_eqn": ["g6p_c(abcdef) <-> f6p_c(abcdef)"]}
    )
    network = parse_reaction_table(table, "net")
    reactions = {r.id: r for r in network.reactions}
    assert set(reactions) == {"PGI", "PGI_rev"}
    assert reactions["PGI_rev"].stoichiometry_input == {
        "g6p_c": {"abcdef": 1.0},
        "f6p_c": {"abcdef": -1.0},
    }


def _mid_rows(replicate_values):
    rows = []
    for rep, values in replicate_values.items():
        for mi, value in enumerate(values):
            rows.append(
                dict(
                    experiment_id="exp1",
                    met_id="B",
                    ms_id="B_12",
                    measurement_replicate=rep,
                    mass_isotope=mi,
                    intensity=value,
                    intensity_std_error=0.01,
                )
            )
    return rows


def test_parse_mid_measurements_keeps_replicates_separate():
    """Two replicates become two measurements, not one 6-element vector."""
    table = pd.DataFrame(_mid_rows({1: [0.6, 0.3, 0.1], 2: [0.5, 0.4, 0.1]}))
    mids = sorted(parse_mid_measurements(table), key=lambda m: m.replicate)
    assert [m.replicate for m in mids] == [1, 2]
    for mid, expected in zip(mids, ([0.6, 0.3, 0.1], [0.5, 0.4, 0.1]), strict=True):
        assert len(mid.measured_components) == 3
        assert [c.normalized_intensity for c in mid.measured_components] == (
            pytest.approx(expected)
        )


def test_parse_mid_measurements_without_replicate_column():
    """Without a measurement_replicate column every MID is replicate 1."""
    table = pd.DataFrame(_mid_rows({1: [0.6, 0.3, 0.1]})).drop(
        columns="measurement_replicate"
    )
    (mid,) = parse_mid_measurements(table)
    assert mid.replicate == 1


def test_extract_atom_pattern():
    """Valid input is split; invalid input raises a ValueError."""
    assert extract_atom_pattern("Glu(abcde)") == ("Glu", "abcde")
    with pytest.raises(ValueError, match="No atom pattern found in the input: Glu"):
        extract_atom_pattern("Glu")
