"""Unit tests for the FluxomicsDataset data model."""

import pytest
from pydantic import ValidationError

from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset

from .test_flux_measurement import EXAMPLE_FLUX_MEASUREMENT_INPUT
from .test_mid_measurement import EXAMPLE_MID_MEASUREMENT_INPUT
from .test_reaction_network import EXAMPLE_NETWORK_INPUT
from .test_tracer import EXAMPLE_TRACER_EXPERIMENT_INPUT, EXAMPLE_TRACER_INPUT

EXAMPLE_FLUXOMICS_DATASET_INPUT = {
    "reaction_network": EXAMPLE_NETWORK_INPUT,
    "tracers": [EXAMPLE_TRACER_INPUT],
    "tracer_experiments": {"e1": EXAMPLE_TRACER_EXPERIMENT_INPUT},
    "flux_measurements": [EXAMPLE_FLUX_MEASUREMENT_INPUT],
    "mid_measurements": [EXAMPLE_MID_MEASUREMENT_INPUT],
}


def test_fluxomics_dataset():
    """Test good case of loading a fluxomics dataset."""
    FluxomicsDataset.model_validate(EXAMPLE_FLUXOMICS_DATASET_INPUT)


def _flux(reaction_id, replicate):
    return {**EXAMPLE_FLUX_MEASUREMENT_INPUT, "reaction_id": reaction_id, "replicate": replicate}


def _mid(fragment_id, replicate):
    return {
        "experiment_id": "e1",
        "compound_id": "F",
        "fragment_id": fragment_id,
        "replicate": replicate,
        "measured_components": [
            {"mass_isotopomer_id": "0", "measured_intensity": 1.0, "measured_std_dev": 0.01}
        ],
    }


def _dataset(flux_measurements=(), mid_measurements=()):
    return FluxomicsDataset.model_validate(
        {
            **EXAMPLE_FLUXOMICS_DATASET_INPUT,
            "flux_measurements": list(flux_measurements),
            "mid_measurements": list(mid_measurements),
        }
    )


class TestReplicateValidation:
    """Each (experiment, reaction|fragment, replicate) may occur only once."""

    def test_different_reactions_same_replicate_allowed(self):
        """Replicate 1 of several reactions is the normal case."""
        _dataset(flux_measurements=[_flux("v1", 1), _flux("v2", 1)])

    def test_duplicate_flux_measurement_rejected(self):
        """The same reaction and replicate twice is an error."""
        with pytest.raises(ValidationError, match="Duplicate flux measurement"):
            _dataset(flux_measurements=[_flux("v1", 1), _flux("v1", 1)])

    def test_flux_replicates_allowed(self):
        """Replicates 1 and 2 of the same reaction are allowed."""
        _dataset(flux_measurements=[_flux("v1", 1), _flux("v1", 2)])

    def test_duplicate_mid_measurement_rejected(self):
        """The same fragment and replicate twice is an error."""
        with pytest.raises(ValidationError, match="Duplicate MID measurement"):
            _dataset(mid_measurements=[_mid("F_1", 1), _mid("F_1", 1)])

    def test_mid_replicates_allowed(self):
        """Replicates 1 and 2 of the same fragment are allowed."""
        _dataset(mid_measurements=[_mid("F_1", 1), _mid("F_1", 2)])
