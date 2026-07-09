"""Test MDV (Mass Distribution Vector) math utilities.

These test cases are derived from FreeFlux's mdv.ipynb
(docs/source/mdv.ipynb) which provides deterministic expected outputs for:

  1. MDV creation and normalization
  2. Fractional labeling
  3. MDV convolution (condensation product)
  4. Natural isotope abundance correction
  5. Inoculum correction
  6. Natural MDV
  7. Substrate MDV from labeling patterns

NOTE: miemu does not yet have standalone MDV utility functions. These tests
are skipped to document the expected behavior and will be enabled once the
functions are implemented (see review.md roadmap Phase 2, items 8-10).

The expected values below are from FreeFlux docs/source/mdv.ipynb.
"""

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Expected values from FreeFlux docs/source/mdv.ipynb
# ---------------------------------------------------------------------------

# MDV creation + normalization
INPUT_MDV = np.array([0.1121, 0.4252, 0.3153, 0.1254, 0.0220])
EXPECTED_NORMALIZED_MDV = np.array([0.112, 0.425, 0.315, 0.125, 0.022])

# Fractional labeling
EXPECTED_FL = 0.38

# MDV convolution: conv(4-atom MDV, 3-atom MDV) -> 7-atom MDV
INPUT_MDV_1 = np.array([0.1121, 0.4252, 0.3153, 0.1254, 0.0220])
INPUT_MDV_2 = np.array([0.2312, 0.7423, 0.0265])
EXPECTED_CONV = np.array([0.026, 0.182, 0.391, 0.274, 0.107, 0.02, 0.001])

# Natural isotope abundance correction
# correct_for_natural_abundance({'C':8,'H':26,'O':1,'N':1,'Si':2})
INPUT_NAT_CORR = np.array([0.3711, 0.3211, 0.2348, 0.0561, 0.0169])
EXPECTED_NAT_CORR = np.array([0.479, 0.321, 0.2, 0.001, 0.0])

# Inoculum correction
# correct_for_inoculum(0.01)
EXPECTED_INOCULUM_CORR = np.array([0.104, 0.429, 0.318, 0.127, 0.022])

# Natural MDV (4 atoms)
EXPECTED_NATURAL_MDV_4 = np.array([0.958, 0.041, 0.001, 0.0, 0.0])

# Substrate MDV
# get_substrate_MDV([1,2], ['01','11'], [0.25,0.25], [1,1])
EXPECTED_SUBSTRATE_MDV = np.array([0.489, 0.258, 0.253])


# ---------------------------------------------------------------------------
# MDV normalization test (can be done with numpy directly)
# ---------------------------------------------------------------------------


class TestMdvNormalization:
    """Test MDV normalization (sum to 1, clip negatives)."""

    def test_mdv_normalization(self):
        """MDV should be normalized to sum to 1."""
        mid = INPUT_MDV.copy()
        normalized = mid / mid.sum()
        np.testing.assert_allclose(
            normalized, EXPECTED_NORMALIZED_MDV, atol=1e-3
        )

    def test_mdv_sums_to_one(self):
        """Normalized MDV should sum to 1."""
        mid = INPUT_MDV / INPUT_MDV.sum()
        assert abs(mid.sum() - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# Fractional labeling test
# ---------------------------------------------------------------------------


class TestFractionalLabeling:
    """Test fractional labeling calculation.

    fl = sum(i * mdv[i]) / (n_atoms)  where n_atoms = len(mdv) - 1
    """

    def test_fractional_labeling(self):
        """Fractional labeling of the 4-atom MDV should be 0.38."""
        mid = INPUT_MDV / INPUT_MDV.sum()
        n_atoms = len(mid) - 1  # 4 atoms
        fl = sum(i * mid[i] for i in range(len(mid))) / n_atoms
        assert abs(fl - EXPECTED_FL) < 1e-2


# ---------------------------------------------------------------------------
# MDV convolution test (using numpy.convolve)
# ---------------------------------------------------------------------------


class TestMdvConvolution:
    """Test MDV convolution (condensation product of two MIDs).

    The convolution of two MDVs (for metabolites joining) is the discrete
    convolution: conv(mdv1, mdv2)[k] = sum(mdv1[i] * mdv2[k-i]).
    This is exactly numpy.convolve.
    """

    def test_convolution_matches_freeflux(self):
        """numpy.convolve should produce the same result as FreeFlux conv()."""
        mdv1 = INPUT_MDV_1 / INPUT_MDV_1.sum()
        mdv2 = INPUT_MDV_2 / INPUT_MDV_2.sum()
        result = np.convolve(mdv1, mdv2)
        # FreeFlux reports 3 decimal places
        np.testing.assert_allclose(
            np.round(result, 3), EXPECTED_CONV, atol=1e-3
        )

    def test_convolution_identity(self):
        """Convolution with [1] should be identity."""
        mid = np.array([0.3, 0.4, 0.2, 0.1])
        result = np.convolve(mid, np.array([1.0]))
        np.testing.assert_allclose(result, mid)

    def test_convolution_size(self):
        """Convolution of n-atom and m-atom MDVs gives (n+m+1)-element MDV.

        An n-atom MDV has n+1 elements (M+0 through M+n).
        Convolution of arrays of length L1 and L2 gives L1+L2-1 elements.
        So (n+1) + (m+1) - 1 = n + m + 1.
        """
        n_atoms_1, n_atoms_2 = 3, 2  # 3-atom and 2-atom metabolites
        mdv1 = np.array([0.2, 0.3, 0.3, 0.2])  # 4 elements (M+0..M+3)
        mdv2 = np.array([0.5, 0.3, 0.2])  # 3 elements (M+0..M+2)
        result = np.convolve(mdv1, mdv2)
        assert len(result) == n_atoms_1 + n_atoms_2 + 1  # 3+2+1 = 6


# ---------------------------------------------------------------------------
# Natural MDV tests (skipped — function not yet implemented in miemu)
# ---------------------------------------------------------------------------


class TestNaturalMdv:
    """Test natural MDV calculation.

    The natural MDV for n atoms of an element with natural abundance p is
    computed from the binomial expansion of (1-p + p*x)^n.

    For carbon (p ~ 0.011), get_natural_MDV(4) = [0.958, 0.041, 0.001, 0.0, 0.0]
    """

    @pytest.mark.skip(reason="get_natural_mdv not yet implemented in miemu")
    def test_natural_mdv_4_carbons(self):
        """get_natural_mdv(4) should match FreeFlux output."""
        from miemu.fluxomics_data.mdv import get_natural_mdv  # not yet implemented

        result = get_natural_mdv(4)
        np.testing.assert_allclose(
            np.round(result, 3), EXPECTED_NATURAL_MDV_4, atol=1e-3
        )

    @pytest.mark.skip(reason="get_natural_mdv not yet implemented in miemu")
    def test_natural_mdv_sums_to_one(self):
        """Natural MDV should sum to 1."""
        from miemu.fluxomics_data.mdv import get_natural_mdv

        result = get_natural_mdv(5)
        assert abs(result.sum() - 1.0) < 1e-10


# ---------------------------------------------------------------------------
# Natural isotope abundance correction tests (skipped)
# ---------------------------------------------------------------------------


class TestNaturalAbundanceCorrection:
    """Test natural isotope abundance correction.

    This corrects measured MS data for the natural isotope abundance of
    elements in the derivatized metabolite. The correction matrix is built
    from the natural MDVs of each element, and the corrected MDV is
    inv(correction_matrix) @ measured_mdv.

    FreeFlux: MDV.correct_for_natural_abundance({'C':8,'H':26,'O':1,'N':1,'Si':2})
    Input:  [0.3711, 0.3211, 0.2348, 0.0561, 0.0169]
    Output: [0.479, 0.321, 0.2, 0.001, 0.0]
    """

    @pytest.mark.skip(reason="correct_for_natural_abundance not yet implemented")
    def test_natural_abundance_correction(self):
        """Natural abundance correction should match FreeFlux output."""
        from miemu.fluxomics_data.mdv import correct_for_natural_abundance

        result = correct_for_natural_abundance(
            INPUT_NAT_CORR, {"C": 8, "H": 26, "O": 1, "N": 1, "Si": 2}
        )
        np.testing.assert_allclose(
            np.round(result, 3), EXPECTED_NAT_CORR, atol=1e-3
        )


# ---------------------------------------------------------------------------
# Substrate MDV tests (skipped)
# ---------------------------------------------------------------------------


class TestSubstrateMdv:
    """Test substrate MDV calculation.

    FreeFlux: get_substrate_MDV([1,2], ['01','11'], [0.25,0.25], [1,1])
    = [0.489, 0.258, 0.253]

    This represents a 2-carbon substrate (AcCoA) with:
      - 25% labeling pattern '01' (atom 2 labeled) at 100% purity
      - 25% labeling pattern '11' (both atoms labeled) at 100% purity
      - 50% unlabeled (natural)

    Combined: 0.25*[0,1,0] + 0.25*[0,0,1] + 0.5*[1,0,0] = [0.5, 0.25, 0.25]
    (FreeFlux also includes natural isotope correction, giving [0.489, 0.258, 0.253])
    """

    @pytest.mark.skip(reason="get_substrate_mdv not yet implemented in miemu")
    def test_substrate_mdv_with_natural_correction(self):
        """Substrate MDV with natural correction should match FreeFlux output."""
        from miemu.fluxomics_data.mdv import get_substrate_mdv

        result = get_substrate_mdv(
            atom_positions=[1, 2],
            labeling_patterns=["01", "11"],
            percentages=[0.25, 0.25],
            purities=[1.0, 1.0],
        )
        np.testing.assert_allclose(
            np.round(result, 3), EXPECTED_SUBSTRATE_MDV, atol=1e-3
        )

    def test_substrate_mdv_without_natural_correction(self):
        """Substrate MDV without natural correction should be [0.5, 0.25, 0.25].

        This can be computed with basic numpy:
          - Pattern '01' (atom 2 labeled): MID = [0, 1, 0] (M+1)
          - Pattern '11' (both labeled): MID = [0, 0, 1] (M+2)
          - Unlabeled (50%): MID = [1, 0, 0] (M+0)
        """
        # 25% pattern '01' -> [0, 1, 0]
        # 25% pattern '11' -> [0, 0, 1]
        # 50% unlabeled    -> [1, 0, 0]
        result = (
            0.25 * np.array([0, 1, 0])
            + 0.25 * np.array([0, 0, 1])
            + 0.50 * np.array([1, 0, 0])
        )
        np.testing.assert_allclose(
            result, np.array([0.5, 0.25, 0.25]), atol=1e-10
        )
