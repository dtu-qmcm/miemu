"""Functions performing Elementary Metabolite Unit Network Decomposition.

For the original paper see here:

    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling Isotopic
    Distributions. doi:10.1016/j.ymben.2006.09.001


"""

from collections import deque

import pandas as pd

from miemu.fluxomics_data.emu import EMU, EMUMap, EMUReaction
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset
from miemu.fluxomics_data.reaction import AtomPattern, Reaction
from miemu.fluxomics_data.reaction_network import ReactionNetwork


def decompose_network(
    target_EMU: EMU, reaction_network: ReactionNetwork, equivalent_emus={}
) -> pd.DataFrame:
    """
    Return a EMU map with a list of EMUs based on the target compound from the reaction network.

    Parameters
    ----------
    target_EMU: EMU
        The target EMU to start decompose
    reaction_network: ReactionNetwork
        The reaction network to decompose
    equivalent_emus: dict[cpd_id: emu_size:[list]]
        A dictionary of equivalent EMUs formatted with compound id, emu size and a list of EMU atoms in string format: 'Fum':{3: ['123', '234'], 1: ['2', '3']}

    Returns
    -------
    EMUMap
        A EMU map with a set of EMUs and a list of EMU reactions

    """
    MAM = reaction_network.reaction_adjacency_matrix()
    queue = deque([target_EMU])
    visited = set()
    emu_maps = {}
    emu_set = set()

    while queue:
        # Keep poping new EMU added from previous round.
        cur_emu = queue.popleft()
        if cur_emu in visited:
            continue
        visited.add(cur_emu)

        # Add new EMU map if the EMU size is not added
        emu_size = cur_emu.size
        if emu_size not in emu_maps:
            emu_maps[emu_size] = set()

        # Find the reaction that is participated in the current emu
        participated_reactions = _find_participated_reactions(cur_emu, MAM)
        new_map = set()  # Initialize new_map as a set
        for r in participated_reactions:
            new_emu_reactions, new_emus = _atom_mapping_to_reaction(
                cur_emu,
                reaction_network.find_reaction_by_id(r),
                reverse=False,
                equivalent_emus=equivalent_emus,
            )
            new_map.update(
                new_emu_reactions
            )  # Add new_emu_reactions to new_map
            for e in new_emus:
                if e not in visited and e not in queue:
                    queue.append(e)
                emu_set.add(e)
        if len(new_map) > 0:
            emu_maps[emu_size].update(
                new_map
            )  # Add elements of new_map to emu_maps[emu_size] using update()

    return EMUMap(
        emu_map=emu_maps, emu_set=emu_set, equivalent_emus=equivalent_emus
    )


def _find_participated_reactions(cur_emu, MAM):
    """
    Return the reactions in which a given EMU participates within the Metabolite Adjacency Matrix (MAM).

    Parameters
    ----------
    cur_emu: EMU
        The current EMU object that we want to find its participated reactions

    MAM: DataFrame
        DataFrame representing the Metabolite Adjacency Matrix with multi-index columns.

    Returns
    -------
    set
        A set of reactions in which the current EMU's compound participates.
    """
    # Extract reactions for the current EMU's compound
    participated_reactions = MAM.xs(cur_emu.compound, level=0, axis=1).map(
        lambda x: x if isinstance(x, list) and len(x) > 0 else []
    )

    all_participated_reactions = set(
        item
        for sublist in participated_reactions.values.flatten()
        for item in sublist
    )
    return all_participated_reactions


def _atom_mapping_to_reaction(
    emu: EMU, reaction: Reaction, reverse: bool = False, equivalent_emus={}
) -> tuple:
    """
    Given an EMU and reaction information, returns an EMUReaction object.

    Parameters
    ----------
    emu: EMU
        The current EMU compound that maps to EMUs and EMU reactions
    reaction: Reaction
        The target reaction that you would like to map
    reverse: bool
        Whether the reaction is reversible or not
    equivalent_emus: dict
        A dictionary of equivalent EMUs formatted with compound id, emu size and a list of EMU atoms in string format: 'Fum':{3: ['123', '234'], 1: ['2', '3']}

    Returns
    -------
    tuple
        A tuple of two sets, one for EMU Reactions and a set of EMU compounds.
    """
    try:
        atom_transitions = reaction.stoichiometry_input[emu.compound].keys()
    except:
        raise ValueError(
            f"Cannot find the EMU compound in the corresponding reaction"
        )

    emu_reactions = set()
    # Use emu to find matching atoms in given compounds.
    for transition in atom_transitions:
        adjusted_indices = [i - 1 for i in emu.atom_number]
        try:
            matched_atoms = "".join(transition[i] for i in adjusted_indices)
        except:
            raise ValueError(
                f"Cannot find atoms in compound {emu.compound} with indices {emu.atom_number_input}"
            )

        # Extracting the stoichiometry for the specific EMU
        emu_stoichiometry = {}
        emu_reactants = {emu}
        for cpd, stoich in reaction.stoichiometry_input.items():
            for pattern, coeff in stoich.items():

                reactant_matched_atom_number = _find_matchable_atoms(
                    pattern, matched_atoms
                )
                emu_size = len(reactant_matched_atom_number)
                if emu_size != 0:
                    emu_id = f"{cpd}_{reactant_matched_atom_number}"

                    # Handle equivalent EMU cases
                    if cpd in equivalent_emus.keys():
                        eq_emu_size = equivalent_emus[cpd]

                        if emu_size in eq_emu_size.keys():
                            if (
                                reactant_matched_atom_number
                                != eq_emu_size[emu_size][0]
                            ):
                                new_emu_id = f"{cpd}_{eq_emu_size[emu_size][0]}"
                                emu_reactants.add(
                                    EMU(
                                        id=emu_id,
                                        compound=cpd,
                                        atom_number_input=reactant_matched_atom_number,
                                        equivalent_emu=new_emu_id,
                                    )
                                )
                                # Replacing old emu with new name
                                emu_id = new_emu_id
                                reactant_matched_atom_number = eq_emu_size[
                                    emu_size
                                ][0]

                    # Update the EMU stoichiometry
                    if emu_id not in emu_stoichiometry.keys():
                        emu_reactants.add(
                            EMU(
                                id=emu_id,
                                compound=cpd,
                                atom_number_input=reactant_matched_atom_number,
                            )
                        )
                        emu_stoichiometry[emu_id] = -coeff if reverse else coeff
                    else:
                        emu_stoichiometry[emu_id] += (
                            -coeff if reverse else coeff
                        )
        # print(emu_stoichiometry)
        emu_reactions.add(
            EMUReaction(
                reaction_id=reaction.id, emu_stoichiometry=emu_stoichiometry
            )
        )

    return emu_reactions, emu_reactants


def _find_matchable_atoms(pattern: str, matched_atoms: str):
    """Return the positions of matchable atoms between a pattern and matched_atoms."""
    matched_pattern = [
        str(pattern.index(char) + 1)
        for char in matched_atoms
        if char in pattern
    ]
    return "".join(sorted(matched_pattern))
