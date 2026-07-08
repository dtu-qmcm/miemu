"""tracer.py includes the description of tracers and experiments."""

from typing import Dict, List

import numpy as np
from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    PositiveInt,
    field_validator,
    model_validator,
)


class Tracer(BaseModel):
    """
    Tracer Class records the trace compound information.

    Attributes
    ----------
    isotope: str
        Identifier of the tracer used. For instance, [2-13C]A indicates the
        metabolite A is labeled with 13C at the 2nd carbon position.

    compound: str
        tracer compound identifier, e.g. "Glu__L"

    labelled_atom_positions: set[PositiveInt]
        A set of positions of the carbon atoms in the tracer.

    atom_mdv:
        The Mass Distribution Vector (MDV) for the labeled atoms.
        This vector provides the relative abundances of different isotopomers resulting from the tracer incorporation.
        For example, "[0,1]" indicate that there are no unlabeled forms and 100% of the molecules are labeled at the specified positions.

    purity: float
        The purity or enrichment of the tracer, a float between 0 and 1.

    """

    isotope: str
    compound: str
    labelled_atom_positions: set[PositiveInt]
    atom_mdv: list[NonNegativeFloat]
    purity: float = Field(default=1, gt=0, le=1)

    def __repr__(self):
        """Return a string representation of the Tracer instance."""
        atom_positions = ", ".join(map(str, self.labelled_atom_positions))
        return (
            f"<Tracer isotope={self.isotope}, compound={self.compound}, "
            f"labelled_atom_positions=[{atom_positions}], purity={self.purity}>"
        )

    def __hash__(self) -> int:
        """Return a unique hash of the compound."""
        return hash((self.isotope, self.compound, self.purity))

    @field_validator("atom_mdv")
    def validate_mdv(cls, v, values):
        """Return whether the MDV sums up to 1."""
        if sum(v) != 1:
            raise ValueError("The sum of the atom MDV must be 1.")
        return v

    def get_mdv(self) -> np.array:
        """Return the MDV for the tracer considering purity."""
        mdv = (
            np.array(self.atom_mdv, dtype=float) * self.purity
        )  # Apply purity to each isotopomer
        return mdv / mdv.sum()


class TracerExperiment(BaseModel):
    """
    The tracer experiment that takes are dictionary of all tracers and each of the enrichment.

    Attributes
    ----------
    experiment_id:
        Identifier for the experiment.

    tracers: dict[str, Tracer]
        A dictionary of tracers id and Tracer object.

    tracer_ratio: dict[str, float]
        A dictionary of tracers id and enrichment (ratio) value, e.g. 90% of [1,2]A and 10% of [2]B is in the medium.

    """

    experiment_id: str
    tracers: dict[str, Tracer]
    tracer_ratios: dict[str, float]

    def __repr__(self):
        """Return a string representation of the TracerExperiment instance."""
        enrichments_repr = ", ".join(
            [
                f"{isotope}: {enrichment}"
                for isotope, enrichment in self.tracer_ratios.items()
            ]
        )
        return (
            f"<TracerExperiment experiment_id={self.experiment_id}, "
            f"tracer_enrichments={{ {enrichments_repr} }}>"
        )

    @field_validator("tracer_ratios")
    def validate_tracers(cls, v):
        """Validate the tracers in the experiment."""
        if not all(
            isinstance(isotope, str) and isinstance(ratio, float)
            for isotope, ratio in v.items()
        ):
            raise ValueError(
                "Tracers must be a dictionary with tracer ID strings as keys and float as values"
            )
        return v

    def add_tracer(self, tracer: Tracer, ratio: float):
        """Add or update a tracer and its enrichment to the experiment."""
        self.tracers[tracer.isotope] = tracer
        self.tracer_enrichments[tracer.isotope] = ratio

    def update_tracer_enrichment(self, isotope: str, enrichment: float):
        """Update tracer information."""
        if isotope in self.tracers:
            self.tracers[isotope] = enrichment
        else:
            raise ValueError(f"Tracer {isotope} not found in experiment")

    def get_compounds(self) -> Dict[str, List[str]]:
        """
        Return a dictionary of compounds and their associated tracers.

        Returns
        -------
        Dict[str, List[str]]
            A dictionary where keys are compound names and values are lists of tracer IDs that label them.
        """
        compound_dict = {}
        for tracer_id, tracer in self.tracers.items():
            if tracer.compound in compound_dict:
                compound_dict[tracer.compound].append(tracer_id)
            else:
                compound_dict[tracer.compound] = [tracer_id]
        return compound_dict

    def get_labelled_positions(self) -> List[PositiveInt]:
        """
        Return a list of the labelled atom positions in the experiment.

        Returns
        -------
        List[PositiveInt]
            A list of the labelled atom positions in the experiment.
        """
        labelled_positions = []
        for tracer in self.tracers.values():
            labelled_positions.extend(tracer.labelled_atom_positions)
        return set(labelled_positions)

    def get_compound_mid(self, compound: str) -> np.array:
        """
        Calculate the combined MID for a specific compound in the experiment.

        Includes the proportion of the compound that is unlabeled.

        Parameters
        ----------
        compound: str
            The identifier of the compound to calculate the MID for.

        Returns
        -------
        np.array
            An array representing the MID of the compound.
        """
        # Determine the maximum length of the MID vectors based on the number of labeled positions
        max_length = max(
            (
                len(tracer.atom_mdv)
                for tracer in self.tracers.values()
                if tracer.compound == compound
            ),
            default=0,
        )
        combined_mid = np.zeros(max_length)
        total_ratio = 0  # To track the sum of tracer ratios used

        for tracer_id, tracer in self.tracers.items():
            if tracer.compound == compound:
                tracer_mdv = tracer.get_mdv()
                ratio = self.tracer_ratios.get(tracer_id, 0)
                total_ratio += ratio

                # Extend tracer MDV to max length with zeros if necessary
                extended_mdv = np.pad(
                    tracer_mdv, (0, max_length - len(tracer_mdv)), "constant"
                )

                # Weighted addition of tracer MDVs
                combined_mid += ratio * extended_mdv

        # Check for unlabeled portion and adjust the M+0 isotopomer
        unlabeled_portion = 1 - total_ratio
        if unlabeled_portion > 0:
            # Assuming the first position in the MID corresponds to M+0
            combined_mid[0] += unlabeled_portion

        if not combined_mid.any():
            raise ValueError(f"No tracers found for compound {compound}")

        # Normalize to ensure the sum equals 1
        return combined_mid / combined_mid.sum()
