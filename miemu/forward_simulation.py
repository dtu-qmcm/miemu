"""Functions performing Elementary Metabolite Unit Matrix Calculations.

For the original paper see here:

    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling Isotopic
    Distributions. doi:10.1016/j.ymben.2006.09.001


"""

from typing import Dict, List

import numpy as np
import pandas as pd
import sympy as sp

from miemu.fluxomics_data.flux_measurement import FluxMeasurement
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset


def forward_simulation(model, emumap, tracer_experiment_id):
    """Run the EMU forward simulation for a given model and tracer experiment."""
    for i in sorted(emumap.emu_map.keys()):
        matrix = emumap.create_emu_stoichiometry_matrix(emu_size=i)
        m1, m2 = process_and_split_matrix(matrix)

        # Get the reaction rates from the model
        reaction_rates = map_reaction_rates(model)

        # Convert matrix elements into floats through reaction rates
        matrix_np_1 = process_matrix(m1, reaction_rates)
        matrix_np_2 = process_matrix(m2, reaction_rates)

        # Create mid matrix
        tracer_experiment = model.tracer_experiments[tracer_experiment_id]
        emu_list = m2.columns.tolist()
        emu_tracer_mid = {}
        mid_matrix = create_mid_matrix(
            i, emu_list, tracer_experiment, emu_tracer_mid
        )

        # Solve matrix calculation
        solution = solve_matrix(matrix_np_1, matrix_np_2, mid_matrix)

    return solution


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


def map_reaction_rates(dataset: FluxomicsDataset) -> dict:
    """
    Map reaction rates from flux measurements to sympy symbols, ensuring all reactions are valid within the network.

    Parameters
    ----------
    dataset : FluxomicsDataset
        The dataset containing flux measurements and a reaction network.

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
        reaction_symbol = sp.symbols(measurement.reaction_id)

        if measurement.reaction_id not in network_reactions:
            print(
                f"Warning: Reaction {measurement.reaction_id} is not in the reaction network."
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


def solve_matrix(matrix_A, matrix_B, Y):
    """Return the MID of each emu given the A and B matrices."""
    try:
        inverse = np.linalg.inv(matrix_A)
    except:
        raise ValueError("Cannot find inverse of A matrix")
    return inverse @ matrix_B @ Y


def create_mid_matrix(
    emu_size,
    emu_list: List[str],
    tracer_experiment,
    emu_mid: Dict[str, np.array] = {},
) -> np.array:
    """
    Generate a MID matrix for a list of EMUs based on tracer information.

    Parameters
    ----------
    emu_size : int
        The number of atoms in the EMU.
    emu_list : List[str]
        List of EMU IDs.
    tracer_experiment : TracerExperiment
        A TracerExperiment object containing tracer information.
    emu_mid : Dict[str, np.array]
        Dictionary of MID matrices with keys as EMU IDs.

    Returns
    -------
    np.array - MID matrix where each row corresponds to an EMU.
    """

    def _construct_mid_vector(emu):
        mid = np.zeros(emu_size + 1)
        compound, _, atom_pos = emu.rpartition("_")
        # Check if this EMU's compound has a tracer defined
        if compound in tracer_experiment.get_compounds():
            positions = set(
                map(int, atom_pos)
            )  # Convert positions string to a set of integers
            mid = calculate_tracer_mid(compound, positions, tracer_experiment)
        elif emu in emu_mid:
            mid = emu_mid[emu]
        else:
            # If no tracer matches, default MID is 100% unlabeled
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
    print(emu_list, matrix)
    return matrix


def calculate_tracer_mid(compound, positions, tracer_experiment) -> np.array:
    """
    Calculate the MID vector for a specific EMU based on a list of tracers.

    Parameters
    ----------
    compound : str
        The compound name of the EMU.
    positions : set[int]
        Set of labeled atom positions in the EMU.
    tracer_experiment : TracerExperiment
        A TracerExperiment object containing tracer information.

    Returns
    -------
    np.array
        The MID vector for the EMU.
    """
    # Determine the maximum position to ensure the MID vector covers all positions
    max_position = max(
        max(tr.labelled_atom_positions, default=0)
        for tr in tracer_experiment.tracers.values()
        if tr.compound == compound
    )
    mid_vector = np.zeros(
        max_position + 1
    )  # +1 to handle zero-based index for Python

    # Sum contributions from each tracer applicable to this compound
    for tracer in tracer_experiment.tracers.values():
        if tracer.compound == compound:
            tracer_contribution = np.zeros(max_position + 1)
            for pos in tracer.labelled_atom_positions:
                adjusted_pos = pos - 1  # Adjust for zero-based index
                if adjusted_pos < len(tracer.atom_mdv):
                    tracer_contribution[adjusted_pos] = (
                        tracer.atom_mdv[adjusted_pos] * tracer.purity
                    )
            # Scale by the ratio of this tracer in the experiment
            ratio = tracer_experiment.tracer_ratios.get(tracer.isotope, 0)
            mid_vector += ratio * tracer_contribution

    return mid_vector / np.sum(
        mid_vector
    )  # Normalize the MID vector to sum to 1
