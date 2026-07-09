"""fluxomics_dataset.py includes the classes of a fluxomics dataset."""

from pathlib import Path
from typing import Dict, List, Union

import sympy as sp
from pydantic import BaseModel, field_validator

from miemu.fluxomics_data.flux_measurement import FluxMeasurement
from miemu.fluxomics_data.mid_measurement import MIDMeasurement
from miemu.fluxomics_data.reaction_network import ReactionNetwork
from miemu.fluxomics_data.tracer import Tracer, TracerExperiment


class FluxomicsDataset(BaseModel):
    """
    A class that encapsulates all data relevant to a fluxomics dataset.

    This class holds information about a specific fluxomics study, including
    the reaction network, tracers used, tracer experiments, and measurements
    of fluxes and metabolite isotopomer distributions (MIDs).

    Parameters
    ----------
    reaction_network : ReactionNetwork
        The reaction network model associated with the dataset.
    tracers : List[Tracer]
        A list of tracers used in the fluxomics experiments.
    tracer_experiments : Dict[str, TracerExperiment]
        A dictionary of tracer experiments keyed by experiment ID.
    flux_measurements : List[FluxMeasurement]
        A list of flux measurements.
    mid_measurements : List[MIDMeasurement]
        A list of Metabolite Isotopomer Distribution (MID) measurements.

    Examples
    --------
    >>> from miemu import FluxomicsDataset
    >>> ds = FluxomicsDataset.from_directory("data/tca_cycle")
    """

    reaction_network: ReactionNetwork
    tracers: List[Tracer]
    tracer_experiments: Dict[str, TracerExperiment]
    flux_measurements: List[FluxMeasurement]
    mid_measurements: List[MIDMeasurement]

    def __repr__(self):
        """Return a string representation of the fluxomics data."""
        return (
            f"<FluxomicsDataset, "
            f"num_reactions={len(self.reaction_network.reactions)}, "
            f"num_compounds={len(self.reaction_network.compounds)}, "
            f"num_tracers={len(self.tracers)}, "
            f"num_tracer_experiments={len(self.tracer_experiments)}, "
            f"num_flux_measurements={len(self.flux_measurements)}, "
            f"num_mid_measurements={len(self.mid_measurements)}>"
        )

    def __eq__(self, other):
        """Check equality with another FluxomicsDataset instance."""
        if not isinstance(other, FluxomicsDataset):
            return NotImplemented

        return (
            self.reaction_network == other.reaction_network
            and self.tracers == other.tracers
            and self.tracer_experiments == other.tracer_experiments
            and self.flux_measurements == other.flux_measurements
            and self.mid_measurements == other.mid_measurements
        )

    @classmethod
    def from_directory(
        cls, directory: Union[str, Path]
    ) -> "FluxomicsDataset":
        """Load a dataset from a directory using conventional file names.

        Auto-discovers ``reactions.csv``, ``tracers.csv``, ``flux.csv``,
        and ``ms_measurements.csv`` in *directory*.  All files except
        ``reactions.csv`` are optional.

        Parameters
        ----------
        directory : str or Path
            Path to the data directory.

        Returns
        -------
        FluxomicsDataset
        """
        from miemu import load_dataset_from_directory

        return load_dataset_from_directory(directory)

    @classmethod
    def from_json(cls, filename: Union[str, Path]) -> "FluxomicsDataset":
        """Load a dataset from a previously exported JSON file.

        Parameters
        ----------
        filename : str or Path
            Path to the JSON file (created by
            :func:`miemu.export_fluxomics_dataset_to_json`).

        Returns
        -------
        FluxomicsDataset
        """
        from miemu.data_preparation import import_fluxomics_dataset_from_json

        return import_fluxomics_dataset_from_json(filename)

    @field_validator("flux_measurements")
    def check_unique_replicates(cls, v) -> List[FluxMeasurement]:
        """Check flux measurement ids are unique for each experiment."""
        for measurement in v:
            experiment_replicates = {}
            # TODO: rxn_id is not unique
            if measurement.experiment_id in experiment_replicates:
                if (
                    measurement.replicate
                    in experiment_replicates[measurement.experiment_id]
                ):
                    raise ValueError(
                        f"Duplicate replicate {measurement.replicate} found for experiment_id {measurement.experiment_id}"
                    )
                experiment_replicates[measurement.experiment_id].add(
                    measurement.replicate
                )
            else:
                experiment_replicates[measurement.experiment_id] = {
                    measurement.replicate
                }

        return v
