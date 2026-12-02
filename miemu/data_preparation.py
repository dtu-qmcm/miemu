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

    Rows are grouped into one :class:`MIDMeasurement` per
    (experiment, compound, fragment, replicate).  The replicate is read from
    the optional ``measurement_replicate`` column (default 1), so replicate
    MIDs stay separate instead of being merged into one vector.

    Parameters
    ----------
    measurements_table : pd.DataFrame
        Result of running pd.read_csv against a suitable table, e.g.
        https://github.com/dtu-qmcm/emu/blob/main/data/test_data/ms_measurements.csv

    Returns
    -------
    List[MIDMeasurement]
        A list of MIDMeasurement objects loaded from the file.
    """
    out = list()
    measurements_dict = dict()
    has_replicates = "measurement_replicate" in measurements_table.columns
    for _, row in measurements_table.iterrows():
        experiment_id = row["experiment_id"]
        compound_id = row["met_id"]
        fragment_id = row["ms_id"]
        replicate = 1
        if has_replicates and not pd.isna(row["measurement_replicate"]):
            replicate = int(row["measurement_replicate"])
        key = (experiment_id, compound_id, fragment_id, replicate)
        if key not in measurements_dict.keys():
            measurements_dict[key] = {
                "experiment_id": experiment_id,
                "compound_id": compound_id,
                "fragment_id": fragment_id,
                "replicate": replicate,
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


# One term of a reaction side: optional coefficient, compound ID, optional
# atom pattern.  The coefficient must be separated from the compound by '*'
# or whitespace ("0.5*Suc", "2 A"), so compound IDs may start with a digit
# ("2pg", "13dpg").  Compound IDs are word characters, so underscores are
# allowed ("glc__D", "g6p_c").
_REACTION_TERM_RE = re.compile(
    r"^(?:(?P<coeff>\d+(?:\.\d*)?|\.\d+)\s*(?:\*\s*|\s+))?"
    r"(?P<compound>\w+)"
    r"\s*(?:\((?P<atoms>[^()]*)\))?$"
)


def parse_reaction_equation(
    equation: str,
) -> Tuple[Dict[str, Dict[str, float]], bool]:
    """
    Parse a reaction equation into a dictionary combining stoichiometry and atom transitions.

    The format is ``<side> -> <side>`` (irreversible) or ``<side> <-> <side>``
    (reversible), where each side is a ``+``-separated list of terms
    ``[coefficient*]Compound(atoms)``, for example
    ``0.5*Suc(abcd) + 0.5*Suc(dcba) -> 0.5*Fum(abcd) + 0.5*Fum(dcba)``.

    * Compound IDs may contain letters, digits and underscores.
    * A coefficient must be separated from the compound by ``*`` or a space.
    * ``Compound()`` or a bare ``Compound`` has no tracked atoms.
    * The right-hand side may be empty for a sink (outflow) reaction,
      e.g. ``B(abc) ->``.

    Parameters
    ----------
    equation : str
        The reaction equation string.

    Returns
    -------
    Tuple[Dict[str, Dict[str, float]], bool]
        A tuple containing:
        - A dictionary mapping compounds to another dictionary with atom
          patterns (e.g. ``"abc"``) and stoichiometric coefficients
          (negative for reactants).
        - A boolean indicating if the reaction is reversible.

    Raises
    ------
    ValueError
        If the direction is missing or a term cannot be parsed.
    """
    if "<->" in equation:
        lhs, rhs = equation.split("<->", 1)
        reversible = True
    elif "->" in equation:
        lhs, rhs = equation.split("->", 1)
        reversible = False
    else:
        raise ValueError(
            f"Invalid reaction equation '{equation}': the direction "
            "('->' or '<->') is missing."
        )

    stoichiometry: Dict[str, Dict[str, float]] = {}

    def parse_side(side: str, sign: int):
        if not side.strip():
            return
        for term in side.split("+"):
            term = term.strip()
            match = _REACTION_TERM_RE.match(term)
            if match is None:
                raise ValueError(
                    f"Cannot parse term '{term}' in reaction equation "
                    f"'{equation}'. Expected '[coefficient*]Compound(atoms)', "
                    "e.g. '0.5*Suc(abcd)'."
                )
            coeff = float(match["coeff"]) if match["coeff"] else 1.0
            atoms = (match["atoms"] or "").replace(" ", "")
            compound_stoich = stoichiometry.setdefault(match["compound"], {})
            compound_stoich[atoms] = compound_stoich.get(atoms, 0.0) + coeff * sign

    parse_side(lhs, -1)  # Negative coefficients for LHS
    parse_side(rhs, 1)  # Positive coefficients for RHS

    if not stoichiometry:
        raise ValueError(f"Reaction equation '{equation}' has no compounds.")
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
    reactions_set: Set[Reaction] = set()

    for _, row in reaction_table.iterrows():
        stoichiometry, reversible = parse_reaction_equation(str(row["rxn_eqn"]))
        reaction = Reaction(
            id=str(row["rxn_id"]),
            name=str(row["rxn_id"]),
            stoichiometry_input=stoichiometry,
            reversible=reversible,
        )
        reactions_set.add(reaction)

        # Create the reverse reaction
        if reversible == True:
            reversed_stoichiometry = reverse_stoichiometry(stoichiometry)
            reaction_rev = Reaction(
                id=f"{row['rxn_id']}_rev",
                name=f"{row['rxn_id']}_rev",
                stoichiometry_input=reversed_stoichiometry,
                reversible=False,
            )
            reactions_set.add(reaction_rev)

    return ReactionNetwork(
        id=network_id,
        name=network_name,
        reactions=reactions_set,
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
        raise ValueError(
            f"No atom pattern found in the input: {compound_pattern}"
        )
