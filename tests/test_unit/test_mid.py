"""Test the MID utilities."""

import numpy as np
from scipy.stats import binom

from miemu.mid import (
    NATURAL_13C,
    convolve,
    natural_mid,
    positional_mid,
    substrate_mid,
)


def test_natural_mid_is_binomial():
    """Test that natural abundance gives a binomial MID."""
    expected = binom.pmf(np.arange(5), 4, NATURAL_13C)
    assert np.allclose(natural_mid(4), expected)


def test_positional_mid():
    """Test that 99% labelled atoms give OpenFLUX's input MID."""
    expected = [0.01**3, 3 * 0.99 * 0.01**2, 3 * 0.99**2 * 0.01, 0.99**3]
    assert np.allclose(positional_mid([0.99] * 3), expected)


def test_convolve():
    """Test that combining EMUs adds their mass shifts."""
    found = convolve(np.array([0.5, 0.5]), np.array([0.0, 1.0]))
    assert np.allclose(found, [0.0, 0.5, 0.5])


def test_substrate_mid_mixture():
    """Test a mixture of [1-13C] and unlabelled substrate."""
    labelled = [((1.0, 0.0, 0.0), 1.0), ((0.0, 0.0, 0.0), 3.0)]
    assert np.allclose(substrate_mid((1, 2), labelled), [0.75, 0.25, 0.0])
    assert np.allclose(substrate_mid((2, 3), labelled), [1.0, 0.0, 0.0])


def test_unlabelled_substrate_is_natural():
    """Test that a substrate without labelled forms is at natural abundance."""
    assert np.allclose(substrate_mid((1, 3)), natural_mid(2))
