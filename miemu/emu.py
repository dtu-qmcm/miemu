"""Functions performing Elementary Metabolite Unit calculations.

For the original paper see here:

    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling Isotopic
    Distributions. doi:10.1016/j.ymben.2006.09.001


"""

from typing import List

from pydantic import BaseModel

from miemu.fluxomics_data.emu_map import EMUMap, EMUReaction
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset
from miemu.fluxomics_data.reaction_network import Reaction


class EMUTransition(BaseModel):
    """Stub for EMUTransition data model."""


class EMUReaction(BaseModel):
    """Stub for EMUReaction data model."""


def emu_decomposition(fluxomics_dataset: FluxomicsDataset) -> EMUMap:
    """
    Convert a FluxomicsDataset to an EMUMap through EMU decomposition.

    Parameters
    ----------
    fluxomics_dataset : FluxomicsDataset
        The FluxomicsDataset to be converted.

    Returns
    -------
    EMUMap
        The resulting EMU map from the decomposition.
    """
    emu_reactions = []

    for reaction in fluxomics_dataset.reaction_network.reactions:
        # Determine the EMUs for this reaction
        emus = determine_emus(reaction)

        # Create EMUReaction objects based on the EMUs
        for emu in emus:
            emu_reaction = create_emu_reaction(reaction, emu)
            emu_reactions.append(emu_reaction)

    return EMUMap(emu_map=emu_reactions)


def determine_emus(reaction: Reaction) -> List:
    """
    Determine the EMUs in a given reaction.

    Parameters
    ----------
    reaction : Reaction
        The reaction to analyze.

    Returns
    -------
    List
        A list of EMUs involved in the reaction.
    """
    # Placeholder for logic to determine EMUs in the reaction
    # This will likely involve analyzing the reaction's compounds
    # and their labeled atoms, considering tracer data
    return []


def create_emu_reaction(reaction: Reaction, emu) -> EMUReaction:
    """
    Create an EMUReaction based on a reaction and an EMU.

    Parameters
    ----------
    reaction : Reaction
        The reaction from which the EMUReaction is derived.
    emu
        The EMU for which the EMUReaction is created.

    Returns
    -------
    EMUReaction
        The created EMUReaction.
    """
    # Placeholder for logic to create an EMUReaction based on the reaction and EMU
    # This will involve setting up the stoichiometry and atom transitions
    # according to the specifics of the reaction and the EMU
    return EMUReaction(...)


def emu_simulate(df: FluxomicsDataset):
    """Perform the second part of the EMU algorithm.

    Specifically, given a set of fluxes, a list of EMU reactions, and a set of
    known mass isotopomer distributions (i.e. tracers), find the steady state
    mass isotopomer distribution vector for any EMU.

    Questions:

     - what should the return value be?
    """
