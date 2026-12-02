"""Unit tests for the Reaction model's validation."""

import pytest
from pydantic import ValidationError

from miemu.fluxomics_data.reaction import Reaction


def _reaction(stoichiometry):
    return Reaction(id="r", stoichiometry_input=stoichiometry)


class TestAtomBalance:
    """Every atom letter must map from reactants to products."""

    def test_balanced_reaction(self):
        """A(ab) + C(c) -> B(abc) is balanced."""
        _reaction({"A": {"ab": -1}, "C": {"c": -1}, "B": {"abc": 1}})

    def test_symmetric_reaction(self):
        """Half-weighted symmetric patterns balance letter by letter."""
        _reaction(
            {
                "Suc": {"abcd": -0.5, "dcba": -0.5},
                "Fum": {"abcd": 0.5, "dcba": 0.5},
            }
        )

    def test_different_letters_with_equal_index_sum_rejected(self):
        """A(ab) -> B(c): index sums match (1+2 == 3) but atoms do not."""
        with pytest.raises(ValidationError, match="Unbalanced atoms"):
            _reaction({"A": {"ab": -1}, "B": {"c": 1}})

    def test_lost_atom_rejected(self):
        """A(abc) -> B(ab) loses atom c."""
        with pytest.raises(ValidationError, match="atom 'c'"):
            _reaction({"A": {"abc": -1}, "B": {"ab": 1}})

    def test_wrong_coefficient_rejected(self):
        """0.5*A(ab) -> B(ab) only supplies half of each atom."""
        with pytest.raises(ValidationError, match="Unbalanced atoms"):
            _reaction({"A": {"ab": -0.5}, "B": {"ab": 1}})

    def test_compounds_without_atoms(self):
        """Cofactors with an empty pattern do not affect the balance."""
        _reaction({"G": {"ab": -1}, "H": {"": -1}, "J": {"": 1}, "I": {"ab": 1}})


class TestSinkAndSourceReactions:
    """Outflow reactions are allowed; inflow-from-nothing is not."""

    def test_sink_reaction_allowed(self):
        """B(abc) -> (nothing) is a valid sink and skips the atom balance."""
        reaction = _reaction({"B": {"abc": -1}})
        assert reaction.is_sink

    def test_normal_reaction_is_not_sink(self):
        """A reaction with products is not a sink."""
        assert not _reaction({"A": {"ab": -1}, "B": {"ab": 1}}).is_sink

    def test_source_reaction_rejected(self):
        """-> A(abc) is rejected with a helpful message."""
        with pytest.raises(ValidationError, match="Source reactions"):
            _reaction({"A": {"abc": 1}})

    def test_empty_stoichiometry_rejected(self):
        """A reaction must contain at least one compound."""
        with pytest.raises(ValidationError, match="non-empty"):
            _reaction({})
