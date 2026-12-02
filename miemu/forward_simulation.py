"""Functions performing Elementary Metabolite Unit Matrix Calculations.

For the original paper see here:

    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling Isotopic
    Distributions. doi:10.1016/j.ymben.2006.09.001


"""

import math
from typing import Dict, List

import numpy as np
import pandas as pd
import sympy as sp

from miemu.fluxomics_data.emu import parse_atom_positions
from miemu.fluxomics_data.flux_measurement import FluxMeasurement
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset


def forward_simulation(model, emumap, tracer_experiment_id, fluxes=None):
    """Run the EMU forward simulation for a given model and tracer experiment.

    Solves the EMU steady-state mass balance A·x = B·y for each EMU size
    (ascending), cascading solved MIDs from smaller sizes into the Y matrix
    of larger sizes.

    Parameters
    ----------
    model : FluxomicsDataset
        The dataset containing flux measurements and tracer experiments.
    emumap : EMUMap
        The decomposed EMU network from ``decompose_network``.
    tracer_experiment_id : str
        Key into ``model.tracer_experiments``.
    fluxes : dict[str, float], optional
        If provided, overrides the dataset's flux measurements.  Keys are
        reaction IDs, values are flux values.  Used by the inverse fitter.

    Returns
    -------
    dict[str, numpy.ndarray]
        Mapping from EMU ID (e.g. ``"Glu_12345"``) to its simulated MID
        vector.
    """
    tracer_experiment = model.tracer_experiments[tracer_experiment_id]
    if fluxes is not None:
        reaction_rates = {sp.symbols(rid): val for rid, val in fluxes.items()}
    else:
        reaction_rates = map_reaction_rates(model, experiment_id=tracer_experiment_id)

    # Accumulate solved MIDs across sizes — the cascade.
    solved_mids: dict[str, np.ndarray] = {}

    for size in sorted(emumap.emu_map.keys()):
        matrix = emumap.create_emu_stoichiometry_matrix(emu_size=size)
        matrix_a, matrix_b = process_and_split_matrix(matrix)

        matrix_np_a = process_matrix(matrix_a, reaction_rates)
        matrix_np_b = process_matrix(matrix_b, reaction_rates)

        # Source EMU IDs (columns of B) — substrates and previously solved EMUs.
        source_emus = matrix_b.columns.tolist()

        # Build the Y matrix (substrate / cascaded MIDs).
        mid_matrix = create_mid_matrix(
            size, source_emus, tracer_experiment, solved_mids
        )

        # Solve A⁻¹ B Y  →  X (one row per product EMU).
        solution = solve_matrix(matrix_np_a, matrix_np_b, mid_matrix)

        # Product EMU IDs (rows of A == index of A).
        product_emus = matrix_a.index.tolist()
        for j, emu_id in enumerate(product_emus):
            mid_vec = solution[j]
            solved_mids[emu_id] = mid_vec

    return solved_mids


def process_and_split_matrix(matrix):
    """
    Return A and B matrices according to the EMU algorithm.

    Parameters
    ----------
    matrix : pd.DataFrame
        The matrix to be processed and split, typically representing stoichiometries or interactions within an EMU network.

    Returns
    -------
    tuple of pd.DataFrame
        A tuple containing two pandas DataFrames after splitting and processing the input matrix. The first matrix's diagonal is adjusted to include non-NaN values from corresponding rows.
    """
    # Remove columns with all NaN values
    cleaned_matrix = matrix.dropna(axis=1, how="all")

    # Identify the row indices to split the matrix
    split_indices = [
        idx for idx in matrix.index if idx not in cleaned_matrix.columns
    ]

    # Split the matrix into two based on the identified indices
    matrix_A = (cleaned_matrix.loc[~cleaned_matrix.index.isin(split_indices)]).T
    matrix_B = (cleaned_matrix.loc[cleaned_matrix.index.isin(split_indices)]).T

    # Adjust the diagonal of the first matrix
    for i in range(len(matrix_A)):
        non_nan_values = (
            matrix_A.iloc[i].dropna().tolist()
            + matrix_B.iloc[i].dropna().tolist()
        )
        updated_values = 0
        for item in non_nan_values:
            # Copy the list to avoid modifying the original matrices
            updated_values += -1 * item.copy()

        # Assign the updated list to the diagonal element
        matrix_A.iat[i, i] = updated_values

    matrix_B = matrix_B.map(lambda x: -x if not pd.isnull(x) else x)

    return matrix_A, matrix_B


def map_reaction_rates(dataset: FluxomicsDataset, experiment_id: str = None) -> dict:
    """
    Map reaction rates from flux measurements to sympy symbols, ensuring all reactions are valid within the network.

    Parameters
    ----------
    dataset : FluxomicsDataset
        The dataset containing flux measurements and a reaction network.
    experiment_id : str, optional
        If provided, only flux measurements matching this experiment ID are
        used.  Otherwise all measurements are used (last wins).

    Returns
    -------
    dict
        A dictionary where keys are sympy symbols of reaction IDs and values are the measured fluxes.
    """
    reaction_rate_dict = {}
    network_reactions = {
        reaction.id for reaction in dataset.reaction_network.reactions
    }

    for measurement in dataset.flux_measurements:
        if experiment_id is not None and measurement.experiment_id != experiment_id:
            continue
        reaction_symbol = sp.symbols(measurement.reaction_id)

        if measurement.reaction_id not in network_reactions:
            import logging
            logging.warning(
                f"Reaction {measurement.reaction_id} is not in the reaction network."
            )
        else:
            reaction_rate_dict[reaction_symbol] = measurement.measured_flux

    return reaction_rate_dict


def process_matrix(matrix_df: pd.DataFrame, fluxes: dict) -> np.ndarray:
    """
    Return the matrix based on reaction fluxes.

    Parameters
    ----------
    matrix_df : pd.DataFrame
        The matrix to be processed, typically representing stoichiometries or interactions within an EMU network.
    fluxes : dict
        A dictionary of reaction sympy symbols and flux values.

    Returns
    -------
    numpy.ndarray
        A NumPy array of calculated reaction fluxes.
    """
    # Define the lambda function for substitution and conversion
    process_element = lambda x: (
        float(x.subs(fluxes)) if isinstance(x, sp.Expr) else 0
    )

    # Apply the lambda function to each element in the DataFrame
    processed_matrix = matrix_df.map(process_element)

    # Convert the processed DataFrame to a NumPy array
    return processed_matrix.to_numpy(dtype=float)


def solve_matrix(matrix_A, matrix_B, Y, tol=1e-6):
    """Return the MID of each EMU given the A and B matrices.

    Solves ``X = A⁻¹ B Y`` where each row of ``X`` is a product EMU's MID.

    The EMU balance is constructed so that ``A·1 = B·1`` for every node (the
    diagonal of ``A`` is the negative row-sum of the other entries), and each
    input MID (row of ``Y``) sums to 1.  Consequently every solved row is
    guaranteed to sum to 1 and be non-negative *analytically* — regardless of
    whether the fluxes are stoichiometrically balanced.  So in normal
    operation the clean-up below is a no-op removing only numerical dust.

    A row that deviates beyond ``tol`` (a negative entry below ``-tol`` or a
    sum differing from 1 by more than ``tol``) is not dust: it means ``A`` was
    near-singular (extreme / degenerate fluxes).  ``tol=1e-6`` is far below
    any measurable MID level yet orders of magnitude above the ~1e-8 negatives
    an ill-conditioned-but-usable solve produces.  Rather than silently clip a
    genuinely garbage result into a plausible-looking MID, we raise so the
    caller (the fitter objective / Monte Carlo loop) can penalize or skip it.
    """
    try:
        inverse = np.linalg.inv(matrix_A)
    except np.linalg.LinAlgError:
        raise ValueError("Cannot find inverse of A matrix")
    result = inverse @ matrix_B @ Y

    for i in range(result.shape[0]):
        row = result[i]
        if row.min() < -tol or abs(row.sum() - 1.0) > tol:
            raise ValueError(
                f"EMU row {i}: ill-conditioned EMU solve "
                f"(min={row.min():.2e}, sum={row.sum():.6f}); "
                f"fluxes are likely degenerate/near-singular"
            )
        # Remove floating-point dust and renormalize to a clean distribution.
        row = np.clip(row, 0.0, None)
        result[i] = row / row.sum()
    return result


def create_mid_matrix(
    emu_size,
    emu_list: List[str],
    tracer_experiment,
    emu_mid: Dict[str, np.array],
) -> np.array:
    """
    Generate a MID matrix for a list of EMUs based on tracer information.

    Parameters
    ----------
    emu_size : int
        The number of atoms in the EMU.
    emu_list : List[str]
        List of source EMU IDs (columns of the B matrix).
    tracer_experiment : TracerExperiment
        A TracerExperiment object containing tracer information.
    emu_mid : Dict[str, np.array]
        Dictionary of previously solved MIDs (the cascade).  Keys are EMU IDs.

    Returns
    -------
    np.array
        MID matrix where each row corresponds to a source EMU.
    """

    def _construct_mid_vector(emu):
        compound, _, atom_pos = emu.rpartition("_")
        # Check if this EMU's compound has a tracer defined
        if compound in tracer_experiment.get_compounds():
            positions = set(parse_atom_positions(atom_pos))
            mid = calculate_tracer_mid(compound, positions, tracer_experiment)
        elif emu in emu_mid:
            mid = emu_mid[emu]
        else:
            # If no tracer matches, default MID is 100% unlabeled
            mid = np.zeros(emu_size + 1)
            mid[0] = 1
        return mid

    # Initialize the MID matrix
    mid_matrix = []

    # Iterate over the column names of the matrix
    for emu in emu_list:
        # Handle combined EMUs cases.
        if " * " in emu:
            mid = np.array([1])
            part_emu = emu.split(" * ")
            for part in part_emu:
                mid_part = _construct_mid_vector(part)
                mid = np.convolve(mid, mid_part)
        else:
            mid = _construct_mid_vector(emu)
        mid_matrix.append(mid)

    max_length = max(len(arr) for arr in mid_matrix)
    padded_arrays = [
        np.pad(arr, (0, max_length - len(arr)), "constant")
        for arr in mid_matrix
    ]
    matrix = np.vstack(padded_arrays)
    return matrix


def calculate_tracer_mid(compound, positions, tracer_experiment) -> np.array:
    """
    Calculate the MID vector for a specific EMU based on a list of tracers.

    For each tracer matching the compound, count how many of the EMU's
    atom positions (``k``) are labeled by that tracer.  ``purity`` is the
    per-atom isotopic purity: each of those ``k`` positions is independently
    labeled with probability ``purity``, so the tracer contributes a
    binomial distribution ``Binomial(k, purity)`` over M+0..M+k, scaled by
    the tracer ratio (the same convention as FreeFlux's
    ``get_substrate_MDV``).  With ``purity == 1`` this reduces to a delta at
    M+k.  The remaining (unlabeled) fraction of the substrate contributes to
    M+0.  Natural isotope abundance is not modelled.

    Parameters
    ----------
    compound : str
        The compound name of the EMU.
    positions : set[int]
        Set of atom positions in the EMU (1-indexed).
    tracer_experiment : TracerExperiment
        A TracerExperiment object containing tracer information.

    Returns
    -------
    np.array
        The normalized MID vector for the EMU.
    """
    emu_size = len(positions)
    mid_vector = np.zeros(emu_size + 1)
    total_ratio = 0.0

    for tracer in tracer_experiment.tracers.values():
        if tracer.compound != compound:
            continue

        ratio = tracer_experiment.tracer_ratios.get(tracer.isotope, 0)
        total_ratio += ratio

        # How many of the EMU's atoms are labeled by this tracer?
        labeled_in_emu = len(positions & tracer.labelled_atom_positions)

        # Each labeled position is 13C with probability `purity`,
        # independently: P(M+j) = C(k, j) p^j (1-p)^(k-j).  For k == 0 the
        # tracer only contributes to M+0.
        p = tracer.purity
        for j in range(labeled_in_emu + 1):
            mid_vector[j] += (
                ratio
                * math.comb(labeled_in_emu, j)
                * p**j
                * (1 - p) ** (labeled_in_emu - j)
            )

    # Add unlabeled substrate portion (1 - total_ratio)
    unlabeled_portion = 1.0 - total_ratio
    if unlabeled_portion > 0:
        mid_vector[0] += unlabeled_portion

    # Normalize to sum to 1
    return mid_vector / mid_vector.sum()
