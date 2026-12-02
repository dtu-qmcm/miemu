"""Unit tests for models of fluxomics measurements."""

import pytest
from pydantic import ValidationError

from miemu.fluxomics_data.mid_measurement import (
    MIDMeasurement,
    MIDMeasurementComponent,
)

EXAMPLE_MID_MEASUREMENT_INPUT = {
    "experiment_id": "e1",
    "compound_id": "F",
    "fragment_id": "F1",
    "mass_isotopomer_id": 0,
    "measured_intensity": 0.2,
}


def test_mid_measurement():
    """Test good case of loading a mid measurement."""
    MIDMeasurement.model_validate(EXAMPLE_MID_MEASUREMENT_INPUT)


def _measurement(intensities, sds=None, ids=None):
    sds = sds or [0.01] * len(intensities)
    ids = ids or [str(i) for i in range(len(intensities))]
    return MIDMeasurement(
        experiment_id="e1",
        compound_id="F",
        fragment_id="F_12",
        measured_components=[
            MIDMeasurementComponent(
                mass_isotopomer_id=i, measured_intensity=x, measured_std_dev=s
            )
            for i, x, s in zip(ids, intensities, sds, strict=True)
        ],
    )


def test_zero_intensity_allowed():
    """An undetected mass isotopomer (intensity 0) is valid data."""
    mid = _measurement([0.7, 0.3, 0.0])
    assert [c.normalized_intensity for c in mid.measured_components] == [0.7, 0.3, 0.0]


def test_std_dev_rescaled_with_intensity():
    """Raw ion counts: intensities and SDs are divided by the same total."""
    mid = _measurement([600.0, 300.0, 100.0], sds=[10.0, 10.0, 20.0])
    comps = mid.measured_components
    assert [c.normalized_intensity for c in comps] == pytest.approx([0.6, 0.3, 0.1])
    assert [c.normalized_std_dev for c in comps] == pytest.approx([0.01, 0.01, 0.02])
    # The raw values are kept.
    assert [c.measured_std_dev for c in comps] == [10.0, 10.0, 20.0]


def test_duplicate_mass_isotopomer_rejected():
    """Merged replicates show up as duplicate M+i and must be rejected."""
    with pytest.raises(ValidationError, match="Duplicate mass isotopomer"):
        _measurement([0.6, 0.4, 0.6, 0.4], ids=["0", "1", "0", "1"])


def test_zero_total_rejected():
    """A measurement with no signal cannot be normalized."""
    with pytest.raises(ValidationError, match="zero total intensity"):
        _measurement([0.0, 0.0])


def test_replicate_defaults_to_one():
    """MIDMeasurement.replicate defaults to 1."""
    assert _measurement([0.5, 0.5]).replicate == 1
