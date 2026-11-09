"""MIEMU — Minimum Implementation of Elementary Metabolite Unit Algorithm.

A clean, educational implementation of the EMU framework for 13C
metabolic flux analysis (MFA), based on Antoniewicz et al. (2007).

Quick start::

    import miemu

    ds = miemu.load_dataset("data/tca_cycle")
    target = miemu.EMU(id="Glu_12345", compound="Glu", atom_number_input="12345")
    emumap = miemu.decompose_network(target, ds.reaction_network, equivalent_emus={
        "Suc": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
        "Fum": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
    })
    solutions = miemu.forward_simulation(ds, emumap, "exp1")
    print(solutions["Glu_12345"])
"""

from pathlib import Path
from typing import Optional, Union

from miemu.data_preparation import (
    build_reaction_network,
    export_fluxomics_dataset_to_json,
    import_fluxomics_dataset_from_json,
    load_dataset_from_csv,
)
from miemu.emu_algorithm import decompose_network
from miemu.emu_network import EMUNetwork, build_emu_network
from miemu.fluxomics_data.emu import EMU, EMUMap, EMUReaction
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset
from miemu.fluxomics_data.reaction import Reaction
from miemu.fluxomics_data.reaction_network import ReactionNetwork
from miemu.fluxomics_data.tracer import Tracer, TracerExperiment
from miemu.forward_simulation import forward_simulation
from miemu.stationary import get_mid, simulate_stationary

__all__ = [
    "load_dataset",
    "load_dataset_from_csv",
    "export_fluxomics_dataset_to_json",
    "import_fluxomics_dataset_from_json",
    "build_reaction_network",
    "decompose_network",
    "build_emu_network",
    "forward_simulation",
    "simulate_stationary",
    "get_mid",
    "EMUNetwork",
    "EMU",
    "EMUMap",
    "EMUReaction",
    "FluxomicsDataset",
    "Reaction",
    "ReactionNetwork",
    "Tracer",
    "TracerExperiment",
]


def load_dataset(path: Union[str, Path]) -> FluxomicsDataset:
    """Load a fluxomics dataset from a directory or JSON file.

    If *path* is a directory, the following CSV files are auto-discovered
    by conventional name (all optional — whatever is present is loaded)::

        reactions.csv        — metabolic reactions with atom mapping
        tracers.csv          — tracer definitions and experiment setup
        flux.csv             — measured flux values
        ms_measurements.csv  — measured MID (mass isotopomer) data

    If *path* is a ``.json`` file, it is loaded as a previously exported
    dataset (see :func:`export_fluxomics_dataset_to_json`).

    Parameters
    ----------
    path : str or Path
        Path to a data directory or a ``model.json`` file.

    Returns
    -------
    FluxomicsDataset

    Examples
    --------
    >>> import miemu
    >>> ds = miemu.load_dataset("data/tca_cycle")
    >>> ds = miemu.load_dataset("data/tca_cycle/model.json")
    """
    path = Path(path)

    if path.is_file() and path.suffix == ".json":
        return import_fluxomics_dataset_from_json(path)

    if path.is_dir():
        return load_dataset_from_directory(path)

    raise FileNotFoundError(
        f"Expected a directory or a .json file, got: {path}"
    )


def load_dataset_from_directory(
    directory: Union[str, Path],
    *,
    reaction_file: str = "reactions.csv",
    tracer_file: str = "tracers.csv",
    flux_measurement_file: str = "flux.csv",
    mid_measurement_file: str = "ms_measurements.csv",
) -> FluxomicsDataset:
    """Load a dataset from a directory using conventional file names.

    All files are optional — if a file is missing, the corresponding
    data is simply not loaded (e.g., a directory without
    ``ms_measurements.csv`` yields a dataset with no MID measurements).

    Parameters
    ----------
    directory : str or Path
        Path to the data directory.
    reaction_file, tracer_file, flux_measurement_file, mid_measurement_file : str
        Conventional file names to look for inside *directory*.

    Returns
    -------
    FluxomicsDataset
    """
    directory = Path(directory)

    def _find(name: str) -> Optional[Path]:
        p = directory / name
        return p if p.exists() else None

    rxn = _find(reaction_file)
    trc = _find(tracer_file)
    flx = _find(flux_measurement_file)
    mid = _find(mid_measurement_file)

    if rxn is None:
        raise FileNotFoundError(
            f"No '{reaction_file}' found in {directory}. "
            "A reaction file is required."
        )

    return load_dataset_from_csv(
        tracer_file=trc or rxn,  # fallback to avoid None, but
        flux_measurement_file=flx or rxn,
        mid_measurement_file=mid or rxn,
        reaction_file=rxn,
    ) if (trc and flx and mid) else _load_partial(rxn, trc, flx, mid)


def _load_partial(
    reaction_file: Path,
    tracer_file: Optional[Path],
    flux_measurement_file: Optional[Path],
    mid_measurement_file: Optional[Path],
) -> FluxomicsDataset:
    """Load a dataset when some CSV files may be missing."""
    import logging
    import pandas as pd

    from miemu.data_preparation import (
        parse_reaction_table,
        parse_tracer_table,
        parse_flux_measurements,
        parse_mid_measurements,
    )
    from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset

    logger = logging.getLogger(__name__)

    reaction_table = pd.read_csv(reaction_file)
    reaction_network = parse_reaction_table(reaction_table, "network", "")

    tracers: list = []
    tracer_experiments: dict = {}
    if tracer_file is not None:
        tracer_table = pd.read_csv(tracer_file)
        tracers, tracer_experiments = parse_tracer_table(tracer_table)
    else:
        logger.info("No tracer file found — loading without tracers.")

    flux_measurements: list = []
    if flux_measurement_file is not None:
        flux_table = pd.read_csv(flux_measurement_file)
        flux_measurements = parse_flux_measurements(flux_table)
    else:
        logger.info("No flux measurement file found — loading without fluxes.")

    mid_measurements: list = []
    if mid_measurement_file is not None:
        mid_table = pd.read_csv(mid_measurement_file)
        mid_measurements = parse_mid_measurements(mid_table)
    else:
        logger.info("No MID measurement file found — loading without MIDs.")

    return FluxomicsDataset(
        reaction_network=reaction_network,
        tracers=tracers,
        tracer_experiments=tracer_experiments,
        flux_measurements=flux_measurements,
        mid_measurements=mid_measurements,
    )
