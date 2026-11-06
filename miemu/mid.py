"""Mass isotopologue distribution (MID) utilities.

An MID lists the fractions of an EMU's mass isotopologues M+0 ... M+n. The
substrate and natural abundance MIDs follow OpenFLUX's `inputSubBuilder` and
`cVectGen2`: every carbon is labelled independently, so an EMU's MID is the
convolution of its atoms' `[1 - p, p]` distributions.

These functions describe a model's fixed inputs, so they work in numpy.
"""

from collections.abc import Sequence
from functools import reduce

import numpy as np

# Natural 13C abundance, OpenFLUX's default `natEndo13Cenrich` and
# `natSub13Cenrich`.
NATURAL_13C = 0.0107

# A labelled form of a substrate: per-atom 13C enrichment for every carbon of
# the substrate, and the form's share of the substrate pool.
LabelledForm = tuple[Sequence[float], float]


def convolve(*mids: np.ndarray) -> np.ndarray:
    """Get the MID of the combination of EMUs with the given MIDs."""
    return reduce(np.convolve, mids)


def positional_mid(enrichments: Sequence[float]) -> np.ndarray:
    """Get the MID of an EMU whose atoms are labelled independently.

    Parameters
    ----------
    enrichments : Sequence[float]
        The 13C enrichment of each of the EMU's atoms.
    """
    return convolve(np.ones(1), *(np.array([1 - p, p]) for p in enrichments))


def natural_mid(n_atoms: int, p: float = NATURAL_13C) -> np.ndarray:
    """Get the MID of an EMU of `n_atoms` carbons at natural abundance."""
    return positional_mid([p] * n_atoms)


def substrate_mid(
    positions: Sequence[int],
    labelled: Sequence[LabelledForm] | None = None,
    natural_p: float = NATURAL_13C,
) -> np.ndarray:
    """Get the MID of an input substrate's EMU.

    Parameters
    ----------
    positions : Sequence[int]
        The EMU's atoms, numbered from 1.
    labelled : Sequence[LabelledForm], optional
        The substrate's labelled forms. A substrate without any is at natural
        abundance.
    natural_p : float, default: NATURAL_13C
        Natural 13C abundance of unlabelled substrates.
    """
    if not labelled:
        return natural_mid(len(positions), natural_p)
    total = sum(fraction for _, fraction in labelled)
    return sum(
        fraction / total * positional_mid([enr[i - 1] for i in positions])
        for enr, fraction in labelled
    )
