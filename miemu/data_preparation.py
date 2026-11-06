"""Provides functions prepare_data_x.

These functions should take in a dataframe of measurements and return a
PreparedData object.
"""

import json
import logging
import re
import warnings
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

from miemu.fluxomics_data.compound import Compound
from miemu.fluxomics_data.flux_measurement import FluxMeasurement
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset
from miemu.fluxomics_data.mid_measurement import (
    MIDMeasurement,
    MIDMeasurementComponent,
)
from miemu.fluxomics_data.reaction import Reaction
from miemu.fluxomics_data.reaction_network import ReactionNetwork
from miemu.fluxomics_data.tracer import Tracer, TracerExperiment


def parse_tracer_table(
    tracer_table: pd.DataFrame,
) -> Tuple[List[Tracer], List[TracerExperiment]]:
    """
    Read tracer data from a DataFrame.

    Parameters
    ----------
    tracer_table : pd.DataFrame
        A DataFrame containing tracer and tracer experiment data.

    Returns
    -------
    List[Tracer]
        A list of Tracer objects from the table.
    List[TracerExperiment]
        A list of TracerExperiment objects loaded from the table.
    """
    tracers = {}
    tracer_experiments = {}

    for _, row in tracer_table.iterrows():
        tracer_id = row["tracer_id"]
        experiment_id = row["experiment_id"]

        # Create or update Tracer
        if tracer_id not in tracers:
            tracers[tracer_id] = Tracer(
                isotope=tracer_id,
                compound=row["met_id"],
                labelled_atom_positions=set(json.loads(row["atom_ids"])),
                atom_mdv=json.loads(row["atom_mdv"]),
                purity=row["purity"],
            )

        # Update or create TracerExperiment
        if experiment_id not in tracer_experiments:
            tracer_experiments[experiment_id] = TracerExperiment(
                experiment_id=experiment_id, tracer_ratios={}, tracers={}
            )

        # Link tracer and ratio in the experiment
        tracer_experiments[experiment_id].tracer_ratios[tracer_id] = row[
            "ratio"
        ]
        tracer_experiments[experiment_id].tracers[tracer_id] = tracers[
            tracer_id
        ]

    return list(tracers.values()), tracer_experiments


def parse_flux_measurements(
    measurement_table: pd.DataFrame,
) -> List[FluxMeasurement]:
    """
    Parse flux measurements from a CSV file.

    Parameters
    ----------
    measurement_table : pd.DataFrame
        Result of running pd.read_csv against a suitable table, e.g.
        https://github.com/dtu-qmcm/emu/blob/main/data/test_data/flux.csv

    Returns
    -------
    List[FluxMeasurement]
        A list of FluxMeasurement objects loaded from the file.
    """
    flux_measurements = []
    for _, row in measurement_table.iterrows():
        flux_measurement = FluxMeasurement(
            experiment_id=row["experiment_id"],
            reaction_id=row["rxn_id"],
            replicate=row["replicate"],
            measured_flux=float(row["flux"]),
            measurement_error=float(row["flux_std_error"]),
        )
        flux_measurements.append(flux_measurement)
    return flux_measurements


def parse_mid_measurements(
    measurements_table: pd.DataFrame,
) -> List[MIDMeasurement]:
    """
    Load MID measurements from a CSV file.

    Parameters
    ----------
    file_path : pd.DataFrame
        Result of running pd.read_csv against a suitable table, e.g.
        https://github.com/dtu-qmcm/emu/blob/main/data/test_data/ms_measurements.csv

    Returns
    -------
    List[MIDMeasurement]
        A list of MIDMeasurement objects loaded from the file.
    """
    out = list()
    measurements_dict = dict()
    for _, row in measurements_table.iterrows():
        experiment_id = row["experiment_id"]
        compound_id = row["met_id"]
        fragment_id = row["ms_id"]
        key = (experiment_id, compound_id, fragment_id)
        if key not in measurements_dict.keys():
            measurements_dict[key] = {
                "experiment_id": experiment_id,
                "compound_id": compound_id,
                "fragment_id": fragment_id,
                "measured_components": [],
            }
        measurements_dict[key]["measured_components"].append(
            MIDMeasurementComponent(
                mass_isotopomer_id=str(row["mass_isotope"]),
                measured_intensity=float(row["intensity"]),
                measured_std_dev=float(row["intensity_std_error"]),
            )
        )
    for m in measurements_dict.values():
        out.append(MIDMeasurement.model_validate(m))
    return out


def parse_reaction_equation(
    equation: str,
) -> Tuple[Dict[str, Dict[str, float]], bool]:
    """
    Parse a reaction equation into a dictionary combining stoichiometry and atom transitions.

    Parameters
    ----------
    equation : str
        The reaction equation string.

    Returns
    -------
    Tuple[Dict[str, Dict[Tuple[int, ...], float]], bool]
        A tuple containing:
        - A dictionary mapping compounds to another dictionary with tuples of atom transitions
          and stoichiometric coefficients.
        - A boolean indicating if the reaction is reversible.
    """
    # Remove spaces and identify the reaction direction
    equation = equation.replace(" ", "")
    if "<->" in equation:
        lhs, rhs = equation.split("<->")
        reversible = True
    elif "->" in equation:
        lhs, rhs = equation.split("->")
        reversible = False
    else:
        raise ValueError(
            "Invalid reaction equation format, the direction is missing."
        )

    stoichiometry = {}
    # Define the regex pattern for parsing
    pattern = r"(\d*\.*\d*)\**([A-Za-z0-9_]+)(\(([^)]*)\))*"
    lhs, rhs = re.split("<->|->", equation)

    # Function to parse each side of the equation
    def parse_side(side: str, sign: int):
        for match in re.finditer(pattern, side):
            coeff_str, compound_id, _, atom_transition = match.groups()
            coeff = float(coeff_str) if coeff_str else 1.0

            if compound_id not in stoichiometry:
                stoichiometry[compound_id] = {}

            if atom_transition not in stoichiometry[compound_id]:
                stoichiometry[compound_id][atom_transition] = 0
            elif atom_transition == ():
                if atom_transition == None:
                    atom_transition = ""
                stoichiometry[compound_id][atom_transition] = 0

            stoichiometry[compound_id][atom_transition] += coeff * sign

    # Parse left-hand side and right-hand side
    parse_side(lhs, -1)  # Negative coefficients for LHS
    parse_side(rhs, 1)  # Positive coefficients for RHS

    return stoichiometry, reversible


def reverse_stoichiometry(stoichiometry):
    """
    Reverse the stoichiometry for the reaction to create the reverse reaction.

    Parameters
    ----------
    stoichiometry (dict): A dictionary containing the stoichiometry of the reaction.

    Returns
    -------
    dict: A dictionary containing the reversed stoichiometry.
    """
    rev_stoichiometry = {}
    for compound_id, atom_transition in stoichiometry.items():
        for pattern, coeff in atom_transition.items():
            if compound_id not in rev_stoichiometry:
                rev_stoichiometry[compound_id] = {}
            rev_stoichiometry[compound_id][pattern] = -1 * coeff
    return rev_stoichiometry


def parse_reaction_table(
    reaction_table: pd.DataFrame,
    network_id: str,
    network_name: str = "",
) -> ReactionNetwork:
    """
    Load the reaction network from a CSV file.

    Parameters
    ----------
    reaction_table : pd.DataFrame
        Result of running pd.read_csv against a suitable table, e.g.
        https://github.com/dtu-qmcm/emu/blob/main/data/test_data/reactions.csv

    Returns
    -------
    ReactionNetwork
        A reaction network that consists of reactions and compounds.
    """
    equations = {
        str(row["rxn_id"]): str(row["rxn_eqn"])
        for _, row in reaction_table.iterrows()
    }
    return build_reaction_network(equations, network_id, network_name)


def build_reaction_network(
    equations: dict[str, str],
    network_id: str,
    network_name: str = "",
) -> ReactionNetwork:
    """
    Build a reaction network from atom mapping equations.

    Parameters
    ----------
    equations : dict[str, str]
        Each reaction's equation, keyed by reaction id, in the format of a
        reactions file's `rxn_eqn` column, e.g.
        `"fdp_c(abcdef) <-> dhap_c(abc) + g3p_c(def)"`. A reversible reaction
        becomes two irreversible ones, `id` and `id_rev`.

    Returns
    -------
    ReactionNetwork
        A reaction network that consists of reactions and compounds.
    """
    reactions_set: Set[Reaction] = set()

    for reaction_id, equation in equations.items():
        stoichiometry, reversible = parse_reaction_equation(equation)
        reaction = Reaction(
            id=reaction_id,
            name=reaction_id,
            stoichiometry_input=stoichiometry,
            reversible=reversible,
        )
        reactions_set.add(reaction)

        # Create the reverse reaction
        if reversible == True:
            reversed_stoichiometry = reverse_stoichiometry(stoichiometry)
            reaction_rev = Reaction(
                id=f"{reaction_id}_rev",
                name=f"{reaction_id}_rev",
                stoichiometry_input=reversed_stoichiometry,
                reversible=False,
            )
            reactions_set.add(reaction_rev)

    compounds = {
        Compound(id=compound_id)
        for reaction in reactions_set
        for compound_id in reaction.stoichiometry
    }
    return ReactionNetwork(
        id=network_id,
        name=network_name,
        reactions=reactions_set,
        compounds=compounds,
    )


def load_dataset_from_csv(
    tracer_file: Path,
    flux_measurement_file: Path,
    mid_measurement_file: Path,
    reaction_file: Path,
) -> FluxomicsDataset:
    """
    Load all existing data in a single model.

    Parameters
    ----------
    data_id : str
        The id for the dataset.

    Returns
    -------
    FluxomicsDataset
        A fluxomics dataset model that consists of fluxes, tracers, mid measurements, and a reaction network.

    """
    logging.info("Reading raw data...")
    tracer_table = pd.read_csv(tracer_file)
    flux_measurements_table = pd.read_csv(flux_measurement_file)
    mid_measurements_table = pd.read_csv(mid_measurement_file)
    reactions_table = pd.read_csv(reaction_file)
    logging.info("Parsing tables...")
    tracers, tracer_experiments = parse_tracer_table(tracer_table)
    flux_measurements = parse_flux_measurements(flux_measurements_table)
    mid_measurements = parse_mid_measurements(mid_measurements_table)
    reaction_network = parse_reaction_table(reactions_table, "a")
    logging.info("Aggregating...")
    FD = FluxomicsDataset(
        reaction_network=reaction_network,
        tracers=tracers,
        tracer_experiments=tracer_experiments,
        flux_measurements=flux_measurements,
        mid_measurements=mid_measurements,
    )
    logging.info("Created fluxomics dataset:\n" + repr(FD))
    return FD


def export_fluxomics_dataset_to_json(dataset: FluxomicsDataset, filename: str):
    """
    Export a FluxomicsDataset instance to a JSON file.

    Parameters
    ----------
    dataset : FluxomicsDataset
        The FluxomicsDataset instance to be exported.
    filename : str
        The path of the file where the JSON data will be saved.
    """
    with open(filename, "w", encoding="utf-8") as file:
        json_data = dataset.model_dump_json(indent=4)
        file.write(json_data)


def import_fluxomics_dataset_from_json(filename: Path) -> FluxomicsDataset:
    """
    Import a FluxomicsDataset instance from a JSON file.

    Parameters
    ----------
    filename : str
        The path of the JSON file to be imported.

    Returns
    -------
    FluxomicsDataset
        The imported FluxomicsDataset instance.
    """
    with open(filename, "r", encoding="utf-8") as file:
        json_data = file.read()
        dataset = FluxomicsDataset.model_validate_json(json_data)
        return dataset


def extract_atom_pattern(compound_pattern: str):
    """Extract the atom pattern from a compound pattern string.

    Parameters
    ----------
    compound_pattern : str
        The compound pattern string, e.g., "Glu(abcde)".

    Returns
    -------
    str
        The extracted atom pattern, e.g., "abcde".
    """
    match = re.search(r"(.+)\((.+)\)", compound_pattern)
    if match:
        compound, pattern = match.groups()
        return compound, pattern
    else:
        raise ValueError(f"No atom pattern found in the input: {compound}")
