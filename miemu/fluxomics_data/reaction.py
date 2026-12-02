"""reaction_network.py includes the description of reactions."""

import hashlib
import math
import warnings
from collections import Counter
from typing import Optional

from pydantic import (
    BaseModel,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from miemu.fluxomics_data.compound import Compound

type ReactionStoichiometry = dict[str, dict[AtomPattern, float]]


class Reaction(BaseModel):
    """
    A class to represent a reaction in a reaction network.

    Attributes
    ----------
    id : str
        A unique identifier for the reaction.
    name : str
        The name of the reaction.
    stoichiometry_input : dict[str, float]
        A dictionary with compound names as keys, whose values are maps of atom
        patterns to stoichiometric coefficients.

        For example, {'A': {"abc": -0.5, "bca": -0.5}, "B": {"acb": 1}}
    reversible : bool
        Whether or not the reaction is reversible

    Methods
    -------
    __repr__()
        Returns a string representation of the reaction.

    __hash__()
        Returns an unique id for a reaction.

    check_atom_balance()
        Check if an reaction is mass balanced.

    """

    id: str
    name: Optional[str] = None
    reversible: bool = True
    stoichiometry_input: dict[str, dict[str, float]]
    flux: Optional[float] = None

    @property
    def stoichiometry(self) -> ReactionStoichiometry:
        """Get the stoichiometry in the right form."""
        return {
            compound: {
                AtomPattern(pattern=pattern): coef
                for pattern, coef in compound_stoich.items()
            }
            for compound, compound_stoich in self.stoichiometry_input.items()
        }

    def __repr__(self):
        """Return a string representation of the reaction."""
        return (
            f"Reaction id={self.id}, name={self.name},"
            f"stoichiometry={self.stoichiometry},"
            f"reversible={self.reversible}, "
        )

    def __hash__(self) -> int:
        """Return a unique hash of the reaction."""
        return hash(self.id)

    @field_validator("stoichiometry_input")
    def check_stoichiometry(
        cls, v: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        """Check that the stoichiometry input is non-empty."""
        if not any(v.values()):
            raise ValueError("Stoichiometry must be non-empty.")
        return v

    @property
    def is_sink(self) -> bool:
        """Whether the reaction only consumes compounds (e.g. ``B(abc) ->``).

        Sink (outflow) reactions remove atoms from the system, so they are
        exempt from the atom-balance check.
        """
        coeffs = [c for t in self.stoichiometry_input.values() for c in t.values()]
        return all(c <= 0 for c in coeffs) and any(c < 0 for c in coeffs)

    @model_validator(mode="after")
    def check_atom_balance(self):
        """Check that every labelled atom maps from reactants to products.

        Each atom letter is counted on each side, weighted by the absolute
        stoichiometric coefficient (so ``0.5*Suc(abcd) + 0.5*Suc(dcba)``
        contributes one of each letter).  The reaction is balanced when both
        sides contain the same letters with the same weights.  Sink reactions
        (no products) are allowed; source reactions (no reactants) are not,
        because the substrate MID of a compound created from nothing is
        undefined - model such inputs as a substrate compound instead.
        """
        coeffs = [c for t in self.stoichiometry_input.values() for c in t.values()]
        if all(c >= 0 for c in coeffs):
            raise ValueError(
                f"Reaction {self.id} has no reactants. Source reactions are "
                "not supported; model the input as a substrate compound "
                "(e.g. 'Aext(abc) -> A(abc)') and give it a tracer."
            )
        if self.is_sink:
            return self

        lhs: Counter = Counter()
        rhs: Counter = Counter()
        for transitions in self.stoichiometry_input.values():
            for pattern, coeff in transitions.items():
                side = lhs if coeff < 0 else rhs
                for letter in pattern:
                    side[letter] += abs(coeff)
        for letter in set(lhs) | set(rhs):
            if not math.isclose(lhs[letter], rhs[letter], abs_tol=1e-9):
                raise ValueError(
                    f"Unbalanced atoms in reaction {self.id}: atom "
                    f"'{letter}' appears {lhs[letter]:g} time(s) in reactants "
                    f"and {rhs[letter]:g} time(s) in products."
                )
        return self


class AtomPattern(BaseModel):
    """A string representing the order of labellable atoms in a compound.

    For example "abcd".

    Atom patterns are understood in the context of a reaction. For example if
    the reaction turns compound A with atom pattern "ab" into compound B with
    atom pattern "ba", that means that the reaction swaps the order of the two
    labellable atoms in these compounds.

    Note that atom patterns rely on alphabetical ordering, so only alphabetic
    characters are allowed, and that each atom is represented by a single unique
    character. For simplicity upper case letters are also not allowed.

    Atom patterns can also be represented as tuples of integers.

    """

    pattern_string: str = Field(alias="pattern")

    @field_validator("pattern_string")
    def check_characters(cls, v: str) -> str:
        """Check that the atom pattern is valid."""
        for char in v:
            assert char.isalpha(), f"Found non-alphabetic character {char}."
            assert not char.isupper(), f"Found upper case character {char}."
            assert v.count(char) == 1, f"Found duplicate character {char}."
        return v

    @computed_field
    def pattern_tuple(self) -> tuple[int, ...]:
        """Convert atom pattern to integer representation.

        e.g. "abdc" will become (1,2,4,3).
        """
        return tuple(ord(l) - ord("a") + 1 for l in self.pattern_string)

    def __hash__(self) -> int:
        """Hash an atom pattern."""
        return hash(self.pattern_string)

    def __repr__(self) -> str:
        """Representation of the atom pattern."""
        return self.pattern_string

    def __len__(self) -> int:
        """Legnth of the atom pattern."""
        return len(self.pattern_string)
