"""EMU network decomposition via breadth-first search.

Given a target EMU (e.g. ``Glu_12345``), this module traces backward
through the metabolic network to find all precursor EMUs and the
reactions connecting them.  The result is an :class:`EMUMap` — a
collection of EMU reactions grouped by size, which the forward
simulation solves as a cascading linear system.

Reference
---------
    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling
    Isotopic Distributions. doi:10.1016/j.ymben.2006.09.001
"""

from collections import deque
from typing import Optional

import pandas as pd

from miemu.fluxomics_data.emu import (
    EMU,
    EMUMap,
    EMUReaction,
    format_atom_positions,
    parse_atom_positions,
)
from miemu.fluxomics_data.reaction import Reaction
from miemu.fluxomics_data.reaction_network import ReactionNetwork


def decompose_network(
    target_EMU: EMU,
    reaction_network: ReactionNetwork,
    equivalent_emus: Optional[dict] = None,
) -> EMUMap:
    """Decompose the network from a target EMU via BFS.

    Starting from *target_EMU*, walk backward through the reaction
    network to find all precursor EMUs and the EMU reactions that
    connect them.  The result is grouped by EMU size for the
    cascading forward-simulation solve.

    Parameters
    ----------
    target_EMU : EMU
        The EMU to decompose from (e.g. ``EMU("Glu_12345", "Glu", "12345")``).
    reaction_network : ReactionNetwork
        The metabolic network containing reactions and atom mappings.
    equivalent_emus : dict, optional
        Equivalent EMUs for symmetric metabolites.  Format::

            {"Fum": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]}}

        The first element of each list is the canonical form; other
        elements are remapped to it during decomposition.

    Returns
    -------
    EMUMap
        An EMU map with ``emu_map`` (dict of size → set of EMUReactions)
        and ``emu_set`` (all EMUs discovered).
    """
    if equivalent_emus is None:
        equivalent_emus = {}

    # Build the metabolite adjacency matrix once (cached on the network).
    mam = reaction_network.reaction_adjacency_matrix

    # Pre-build a reaction-ID → Reaction lookup for O(1) access.
    reaction_lookup = {r.id: r for r in reaction_network.reactions}

    # Cache: compound → set of participated reaction IDs.
    # Avoids rebuilding DataFrame slices for the same compound.
    compound_reactions_cache: dict[str, set] = {}

    queue: deque[EMU] = deque([target_EMU])
    visited: set[EMU] = set()
    in_queue: set[EMU] = {target_EMU}
    emu_maps: dict[int, set] = {}
    emu_set: set[EMU] = set()

    while queue:
        cur_emu = queue.popleft()
        in_queue.discard(cur_emu)

        if cur_emu in visited:
            continue
        visited.add(cur_emu)

        emu_size = cur_emu.size
        if emu_size not in emu_maps:
            emu_maps[emu_size] = set()

        # Find participated reactions (cached per compound).
        if cur_emu.compound not in compound_reactions_cache:
            compound_reactions_cache[cur_emu.compound] = (
                _find_participated_reactions(cur_emu, mam)
            )
        participated = compound_reactions_cache[cur_emu.compound]

        new_reactions: set[EMUReaction] = set()
        for rid in participated:
            reaction = reaction_lookup.get(rid)
            if reaction is None:
                continue
            emu_reactions, precursor_emus = _atom_mapping_to_reaction(
                cur_emu, reaction, equivalent_emus=equivalent_emus
            )
            new_reactions.update(emu_reactions)
            for e in precursor_emus:
                emu_set.add(e)
                if e not in visited and e not in in_queue:
                    queue.append(e)
                    in_queue.add(e)

        if new_reactions:
            emu_maps[emu_size].update(new_reactions)

    return EMUMap(
        emu_map=emu_maps, emu_set=emu_set, equivalent_emus=equivalent_emus
    )


def _find_participated_reactions(cur_emu: EMU, mam: pd.DataFrame) -> set:
    """Find all reaction IDs involving *cur_emu*'s compound.

    Parameters
    ----------
    cur_emu : EMU
        The EMU whose compound we look up.
    mam : pd.DataFrame
        Metabolite adjacency matrix (multi-indexed by compound and pattern).

    Returns
    -------
    set[str]
        Reaction IDs in which the compound participates.
    """
    try:
        compound_slice = mam.xs(cur_emu.compound, level=0, axis=1)
    except KeyError:
        return set()

    reactions: set[str] = set()
    for val in compound_slice.values.flatten():
        if isinstance(val, list) and val:
            reactions.update(val)
    return reactions


def _atom_mapping_to_reaction(
    emu: EMU,
    reaction: Reaction,
    equivalent_emus: Optional[dict] = None,
) -> tuple[set, set]:
    """Map an EMU onto a reaction to produce EMUReactions and precursor EMUs.

    Given a *target EMU* and a *reaction* that produces its compound,
    trace the atom mapping to find which precursor EMUs (from other
    compounds) contribute the same atoms.  Returns one or more
    :class:`EMUReaction` objects (one per atom-transition variant of
    the target compound).

    Parameters
    ----------
    emu : EMU
        The target EMU being decomposed (a product of *reaction*).
    reaction : Reaction
        A reaction whose stoichiometry includes *emu*'s compound.
    equivalent_emus : dict, optional
        Symmetry mapping (same format as :func:`decompose_network`).

    Returns
    -------
    emu_reactions : set[EMUReaction]
        EMU reactions derived from *reaction*.
    precursor_emus : set[EMU]
        EMUs that appear as reactants (inputs) in those reactions.
    """
    if equivalent_emus is None:
        equivalent_emus = {}

    if emu.compound not in reaction.stoichiometry_input:
        raise ValueError(
            f"Compound '{emu.compound}' not found in reaction '{reaction.id}'"
        )

    atom_transitions = reaction.stoichiometry_input[emu.compound].keys()
    emu_reactions: set[EMUReaction] = set()

    for transition in atom_transitions:
        # Which atoms of the target compound does this EMU cover?
        adjusted_indices = [i - 1 for i in emu.atom_number]
        try:
            matched_atoms = "".join(transition[i] for i in adjusted_indices)
        except IndexError:
            raise ValueError(
                f"Atom index out of range for compound '{emu.compound}' "
                f"with pattern '{transition}' and EMU positions {emu.atom_number}"
            )

        emu_stoichiometry: dict[str, float] = {}
        precursor_emus: set[EMU] = set()

        for cpd, stoich in reaction.stoichiometry_input.items():
            for pattern, coeff in stoich.items():
                matched_positions = _find_matchable_atoms(pattern, matched_atoms)
                if not matched_positions:
                    continue

                emu_size = len(parse_atom_positions(matched_positions))
                emu_id = f"{cpd}_{matched_positions}"

                # Handle symmetric metabolites: remap to canonical form.
                if cpd in equivalent_emus:
                    eq_sizes = equivalent_emus[cpd]
                    if emu_size in eq_sizes and matched_positions != eq_sizes[emu_size][0]:
                        canonical = eq_sizes[emu_size][0]
                        # Keep original as a labeled equivalent.
                        precursor_emus.add(EMU(
                            id=emu_id,
                            compound=cpd,
                            atom_number_input=matched_positions,
                            equivalent_emu=f"{cpd}_{canonical}",
                        ))
                        emu_id = f"{cpd}_{canonical}"
                        matched_positions = canonical

                # Accumulate stoichiometry.
                if emu_id not in emu_stoichiometry:
                    precursor_emus.add(EMU(
                        id=emu_id,
                        compound=cpd,
                        atom_number_input=matched_positions,
                    ))
                    emu_stoichiometry[emu_id] = coeff
                else:
                    emu_stoichiometry[emu_id] += coeff

        emu_reactions.add(EMUReaction(
            reaction_id=reaction.id,
            emu_stoichiometry=emu_stoichiometry,
        ))

    return emu_reactions, precursor_emus


def _find_matchable_atoms(pattern: str, matched_atoms: str) -> str:
    """Find which positions in *pattern* match the atoms in *matched_atoms*.

    For each character in *matched_atoms*, find its position (1-indexed)
    within *pattern*.  Returns the positions formatted as an EMU atom
    string (numerically sorted; comma-separated if any position is >= 10,
    see :func:`~miemu.fluxomics_data.emu.format_atom_positions`).  Returns
    an empty string if no atom matches.

    Examples
    --------
    >>> _find_matchable_atoms("abcd", "bc")
    '23'
    >>> _find_matchable_atoms("dcbfea", "cb")
    '23'
    >>> _find_matchable_atoms("abcdefghijk", "bk")
    '2,11'
    """
    # Build a lookup for O(1) position finding.
    pos_map = {char: i + 1 for i, char in enumerate(pattern)}
    matched = [pos_map[char] for char in matched_atoms if char in pos_map]
    if not matched:
        return ""
    return format_atom_positions(matched)
