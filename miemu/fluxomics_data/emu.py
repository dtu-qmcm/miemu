"""emu_map.py includes a class for maps that generated from EMU algorithm."""

from typing import Iterable, Optional

import pandas as pd
from pydantic import BaseModel, PositiveInt, computed_field, model_validator
from sympy import Mul, Symbol


def parse_atom_positions(atom_string: str) -> tuple[int, ...]:
    """Parse an EMU atom-position string into 1-indexed integer positions.

    Two formats are accepted:

    * compact, one digit per atom (only for positions 1-9): ``"123"``
    * comma-separated (any positive position): ``"1,2,10"``.  A single
      position is written with a trailing comma, ``"11,"``, because ``"11"``
      is the compact form of atoms 1 and 1.

    Parameters
    ----------
    atom_string : str
        The atom part of an EMU ID, e.g. ``"234"`` in ``"Glu_234"``.

    Returns
    -------
    tuple[int, ...]
        The atom positions, e.g. ``(2, 3, 4)``.

    Raises
    ------
    ValueError
        If the string is empty, contains non-numeric characters, or contains
        a position < 1 or a repeated position (e.g. ``"10"`` or ``"11"`` in
        compact form, which would otherwise be silently read as atoms 1 and 0
        or atoms 1 and 1).
    """
    hint = (
        "For compounds with 10 or more atoms use comma-separated positions, "
        "e.g. '1,2,10', or '11,' for atom 11 alone."
    )
    if "," in atom_string:
        text = atom_string[:-1] if atom_string.endswith(",") else atom_string
        parts = text.split(",")
    else:
        parts = list(atom_string)
    if not parts or not all(p.isdigit() for p in parts):
        raise ValueError(
            f"Invalid EMU atom positions '{atom_string}': expected digits, "
            f"e.g. '123'. {hint}"
        )
    positions = tuple(int(p) for p in parts)
    if any(p < 1 for p in positions):
        raise ValueError(
            f"Invalid EMU atom positions '{atom_string}': positions start "
            f"at 1. {hint}"
        )
    if len(set(positions)) != len(positions):
        raise ValueError(
            f"Invalid EMU atom positions '{atom_string}': repeated position. "
            f"{hint}"
        )
    return positions


def format_atom_positions(positions: Iterable[int]) -> str:
    """Format atom positions as an EMU atom string (inverse of parsing).

    Positions are sorted numerically.  If every position is a single digit
    the compact form (``"123"``) is used, so EMU IDs of small compounds are
    unchanged; otherwise positions are comma-separated (``"1,2,10"``, or
    ``"11,"`` for a single position).

    Parameters
    ----------
    positions : iterable of int
        1-indexed atom positions.

    Returns
    -------
    str
        The EMU atom string.
    """
    ordered = sorted(int(p) for p in positions)
    if all(p <= 9 for p in ordered):
        return "".join(str(p) for p in ordered)
    text = ",".join(str(p) for p in ordered)
    return text + "," if len(ordered) == 1 else text


class EMU(BaseModel):
    """
    A class to represent a EMU. Define EMU (i.e., elementary metabolite unit) object and its operations.

    EMUs in the same metabolite and with the same atom NOs are considered as identical,
    while metabolites which they derived from could be different.

    EMUs can be compared based self.compound_id and self.atom_nos.
    EMU and iterable object of EMUs can also be compared. In this case EMU will be put into
    the same iterable object with single item, and comparison between two iterables are performed.

    Attributes
    ----------
    id: str
        A unique EMU ID.
    compound_id: str
        The associated compound id.
    atom_number: str
        The atom numbers of a compound involved in a reaction, e.g. if first three atoms in A('acbd') is used in EMU map, it will be recorded as '123'.

    Methods
    -------
    __repr__()
        Return a string representation of the EMU reaction.

    """

    id: str
    compound: str
    atom_number_input: str
    equivalent_emu: Optional[str] = None

    def __repr__(self):
        """Return a self-description of the EMU."""
        return f"EMU id: {self.id}, compound id: {self.compound}, atom pattern: {self.atom_number}, equivalent EMU: {self.equivalent_emu}"

    def __hash__(self):
        """Return a unique hash of the EMU."""
        return hash((self.id))

    @computed_field
    @property
    def atom_number(self) -> tuple[int, ...]:
        """Convert atom pattern to integer representation.

        e.g. "234" will become (2,3,4) and "1,2,10" will become (1,2,10).
        """
        return parse_atom_positions(self.atom_number_input)

    @computed_field
    @property
    def size(self) -> PositiveInt:
        """Return the size of EMU."""
        return len(self.atom_number)


class EMUReaction(BaseModel):
    """
    EMU Reaction defined as a subset of atoms that participated in a given reaction of the model.

    Attributes
    ----------
    reaction_id: str
        The reaction id of the corresponding EMU reaction
    emu_stoichiometry: dict[str, dict[str, float]]
        The stoichiometry that describes the atoms that participated in the reaction.
    """

    reaction_id: str
    emu_stoichiometry: dict[str, float]

    def __repr__(self):
        """Return a self-description of the EMU reaction."""
        return f"reaction id: {self.reaction_id}, EMU stoichiometry: {self.emu_stoichiometry}"

    def __hash__(self):
        """Return a unique hash of the EMU."""
        stoich_tuple = tuple(sorted(self.emu_stoichiometry.items()))
        return hash((self.reaction_id, stoich_tuple))

    @model_validator(mode="after")
    def check_emu_balance(self):
        """Check if the atoms are balanced in the EMU reaction."""
        lhs_atoms, rhs_atoms = 0, 0
        for emu_id, coeff in self.emu_stoichiometry.items():
            # EMU IDs follow '<compound>_<atoms>'; compound IDs may contain '_'.
            n_atoms = len(parse_atom_positions(emu_id.rpartition("_")[2]))
            if coeff < 0:  # Reactant
                lhs_atoms += n_atoms * abs(coeff)
            else:  # Product
                rhs_atoms += n_atoms * abs(coeff)

        if lhs_atoms != rhs_atoms:
            raise ValueError(
                f"Unbalanced atoms in the EMU reaction: {lhs_atoms} != {rhs_atoms}"
            )
        return self

    @property
    def flux_symbol(self) -> Symbol:
        """Returns the reaction ID as a sympy symbol."""
        return Symbol(self.reaction_id)

    @computed_field
    @property
    def reactants(self) -> list:
        """Return the list of reactants in the EMU reaction."""
        return [
            emu for emu, stoich in self.emu_stoichiometry.items() if stoich < 0
        ]

    @computed_field
    @property
    def products(self) -> list:
        """Return the list of products in the EMU reaction."""
        return [
            emu for emu, stoich in self.emu_stoichiometry.items() if stoich > 0
        ]


class EMUMap(BaseModel):
    """
    A class for maps that generated from EMU algorithm.

    Attributes
    ----------
    emu_set: [EMU]
        A set of EMUs.
    emu_map: dict[int, [EMUReaction]]
        A dictionary of EMU size as key and a list of EMU reactions.
    """

    emu_set: set[EMU]
    emu_map: dict[int, list]

    def __max__(self) -> int:
        """Return the largest EMU size."""
        return max(self.emu_map.keys())

    def create_emu_stoichiometry_matrix(self, emu_size):
        """
        Return an adjacency matrix based on the EMU map and the EMU size.

        Parameters
        ----------
        emu_size: int
            The EMU size as a key to create the adjacency matrix.

        Returns
        -------
        pd.DataFrame
            An adjacency matrix based on the EMU map and the EMU size.
        """
        # Create matrix indices
        reactants = set()
        products = set()

        for reaction in self.emu_map[emu_size]:
            # Directly extend the sets without checking the length
            reactants.update([" * ".join(reaction.reactants)])
            products.update([" * ".join(reaction.products)])

        # Combine reactants and products into a single tuple for output
        indices = tuple(reactants.union(products))

        # Initialize the DataFrame with indices for both rows and columns
        matrix = pd.DataFrame(index=indices, columns=indices, data=[])
        # Populate the matrix
        for reaction in self.emu_map[emu_size]:
            row_key, col_key = None, None  # Initialize keys

            for emu_id, stoich in reaction.emu_stoichiometry.items():
                if stoich < 0:  # Reactant
                    for idx in indices:
                        # Find the matching reactant row
                        if emu_id in idx.split(" * "):
                            row_key = idx

                elif stoich > 0:  # Product
                    for idx in indices:
                        # Find the matching product column
                        if emu_id in idx.split(" * "):
                            col_key = idx

                # Update the matrix cell with reaction ID and stoichiometry
                if row_key and col_key:
                    cell_value = abs(stoich) * reaction.flux_symbol
                    matrix.at[row_key, col_key] = cell_value
        # Remove columns with all NaN values
        updated_matrix = self._update_flux_ratios(
            matrix.dropna(axis=1, how="all")
        )

        return updated_matrix

    def _update_flux_ratios(self, matrix):
        """Return a new matrix with updated flux ratios."""
        for col in matrix.columns:
            # Initialize a dictionary to count the occurrences of each symbol
            symbol_count = {}

            # Count the occurrences of each symbol in the column
            for item in matrix[col].dropna():
                _, symbol = item.as_coeff_Mul()
                symbol_count[symbol] = symbol_count.get(symbol, 0) + 1

            # Corrected iteration over DataFrame items
            for index, item in matrix[col].dropna().items():
                coeff, symbol = item.as_coeff_Mul()
                if symbol in symbol_count:
                    # Update the coefficient
                    updated_coeff = coeff / symbol_count[symbol]
                    matrix.at[index, col] = updated_coeff * symbol

        return matrix
