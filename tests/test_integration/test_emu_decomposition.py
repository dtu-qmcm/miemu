"""Test EMU network decomposition against the FreeFlux toy model.

The toy model is a 7-reaction TCA cycle subset from FreeFlux
(models/toy/reactions.tsv). Expected decomposition outputs are derived
from the Antoniewicz (2007) EMU algorithm and cross-referenced with
FreeFlux's decomposition of the same network.

See review.md Section 6 for the full test case specification.
"""

from pathlib import Path

import pytest

from miemu.data_preparation import load_dataset_from_csv
from miemu.emu_algorithm import decompose_network
from miemu.fluxomics_data.emu import EMU

HERE = Path(__file__).parent
DATA_DIR = HERE / ".." / ".." / "data" / "tca_cycle"
FLUX_FILE = DATA_DIR / "flux.csv"
MID_FILE = DATA_DIR / "ms_measurements.csv"
REACTION_FILE = DATA_DIR / "reactions.csv"
TRACER_FILE = DATA_DIR / "tracers.csv"

# Equivalent EMUs for symmetric metabolites Suc(abcd,dcba) and Fum(abcd,dcba).
# For the (abcd,dcba) symmetry, position i in 'abcd' maps to position 5-i in 'dcba'.
# So EMU at positions {i,j,k} from 'abcd' is equivalent to {5-i,5-j,5-k} from 'dcba'.
EQUIVALENT_EMUS = {
    "Suc": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
    "Fum": {3: ["123", "234"], 2: ["12", "34"], 1: ["1", "4"]},
}


@pytest.fixture(scope="module")
def dataset():
    """Load the FreeFlux toy model dataset."""
    return load_dataset_from_csv(
        tracer_file=TRACER_FILE,
        flux_measurement_file=FLUX_FILE,
        mid_measurement_file=MID_FILE,
        reaction_file=REACTION_FILE,
    )


@pytest.fixture(scope="module")
def glu_12345_emumap(dataset):
    """Decompose the network starting from the Glu_12345 target EMU."""
    target = EMU(id="Glu_12345", compound="Glu", atom_number_input="12345")
    return decompose_network(target, dataset.reaction_network, equivalent_emus=EQUIVALENT_EMUS)


@pytest.fixture(scope="module")
def glu_123_emumap(dataset):
    """Decompose the network starting from the Glu_123 target EMU."""
    target = EMU(id="Glu_123", compound="Glu", atom_number_input="123")
    return decompose_network(target, dataset.reaction_network, equivalent_emus=EQUIVALENT_EMUS)


@pytest.fixture(scope="module")
def akg_23_emumap(dataset):
    """Decompose the network starting from the AKG_23 target EMU."""
    target = EMU(id="AKG_23", compound="AKG", atom_number_input="23")
    return decompose_network(target, dataset.reaction_network, equivalent_emus=EQUIVALENT_EMUS)


# ---------------------------------------------------------------------------
# Decomposition structure tests
# ---------------------------------------------------------------------------


class TestDecompositionStructure:
    """Test that decompose_network produces the correct EMU sizes and reactions."""

    def test_glu_12345_has_expected_sizes(self, glu_12345_emumap):
        """Glu_12345 decomposition should span sizes 1, 2, 3, and 5."""
        assert sorted(glu_12345_emumap.emu_map.keys()) == [1, 2, 3, 5]

    def test_glu_12345_size5_has_3_reactions(self, glu_12345_emumap):
        """Size 5 should have exactly 3 EMU reactions: v1, v2, v3."""
        size5_reactions = glu_12345_emumap.emu_map[5]
        assert len(size5_reactions) == 3

    def test_glu_12345_size5_reaction_ids(self, glu_12345_emumap):
        """Size 5 reactions should be v1, v2, v3."""
        reaction_ids = {r.reaction_id for r in glu_12345_emumap.emu_map[5]}
        assert reaction_ids == {"v1", "v2", "v3"}

    def test_glu_12345_v3_reaction(self, glu_12345_emumap):
        """v3 at size 5: AKG_12345 -> Glu_12345."""
        v3_reactions = [r for r in glu_12345_emumap.emu_map[5] if r.reaction_id == "v3"]
        assert len(v3_reactions) == 1
        stoich = v3_reactions[0].emu_stoichiometry
        assert stoich["AKG_12345"] == -1.0
        assert stoich["Glu_12345"] == 1.0

    def test_glu_12345_v2_reaction(self, glu_12345_emumap):
        """v2 at size 5: Cit_12345 -> AKG_12345."""
        v2_reactions = [r for r in glu_12345_emumap.emu_map[5] if r.reaction_id == "v2"]
        assert len(v2_reactions) == 1
        stoich = v2_reactions[0].emu_stoichiometry
        assert stoich["Cit_12345"] == -1.0
        assert stoich["AKG_12345"] == 1.0

    def test_glu_12345_v1_reaction(self, glu_12345_emumap):
        """v1 at size 5: OAA_234 + AcCoA_12 -> Cit_12345 (combined reactant EMU)."""
        v1_reactions = [r for r in glu_12345_emumap.emu_map[5] if r.reaction_id == "v1"]
        assert len(v1_reactions) == 1
        stoich = v1_reactions[0].emu_stoichiometry
        assert stoich["Cit_12345"] == 1.0
        # OAA_234 and AcCoA_12 are both reactants (negative coefficients)
        assert stoich["OAA_234"] == -1.0
        assert stoich["AcCoA_12"] == -1.0


# ---------------------------------------------------------------------------
# EMU set membership tests
# ---------------------------------------------------------------------------


class TestEmuSetMembership:
    """Test that key EMUs appear in the decomposition."""

    def test_glu_12345_emu_set_contains_size5_targets(self, glu_12345_emumap):
        """Size 5 target EMUs should be in the EMU set."""
        emu_ids = {e.id for e in glu_12345_emumap.emu_set}
        assert "Glu_12345" in emu_ids
        assert "AKG_12345" in emu_ids
        assert "Cit_12345" in emu_ids

    def test_glu_12345_emu_set_contains_substrate_emus(self, glu_12345_emumap):
        """Substrate EMUs (AcCoA, Asp) should be in the EMU set."""
        emu_ids = {e.id for e in glu_12345_emumap.emu_set}
        assert "AcCoA_12" in emu_ids
        assert any(e.id.startswith("Asp_") for e in glu_12345_emumap.emu_set)

    def test_glu_12345_emu_set_contains_oaa_fum(self, glu_12345_emumap):
        """OAA and Fum EMUs should appear in the decomposition (via v6/v6_rev)."""
        emu_ids = {e.id for e in glu_12345_emumap.emu_set}
        assert any(e_id.startswith("OAA_") for e_id in emu_ids)
        assert any(e_id.startswith("Fum_") for e_id in emu_ids)


# ---------------------------------------------------------------------------
# Multiple target EMU decomposition tests
# ---------------------------------------------------------------------------


class TestMultipleTargetDecomposition:
    """Test decomposition from different target EMUs."""

    def test_glu_123_decomposition_sizes(self, glu_123_emumap):
        """Glu_123 (size 3) decomposition should include sizes 2 and 3."""
        assert 3 in glu_123_emumap.emu_map
        assert 2 in glu_123_emumap.emu_map

    def test_glu_123_size3_has_glu(self, glu_123_emumap):
        """Glu_123 should appear as a product at size 3."""
        size3_reactions = glu_123_emumap.emu_map[3]
        all_products = []
        for r in size3_reactions:
            all_products.extend(r.products)
        assert "Glu_123" in all_products

    def test_akg_23_decomposition_sizes(self, akg_23_emumap):
        """AKG_23 (size 2) decomposition should include size 2."""
        assert 2 in akg_23_emumap.emu_map

    def test_akg_23_size2_has_akg(self, akg_23_emumap):
        """AKG_23 should appear as a product at size 2."""
        size2_reactions = akg_23_emumap.emu_map[2]
        all_products = []
        for r in size2_reactions:
            all_products.extend(r.products)
        assert "AKG_23" in all_products


# ---------------------------------------------------------------------------
# EMU reaction balance tests
# ---------------------------------------------------------------------------


class TestEmuReactionBalance:
    """Test that EMU reactions are atom-balanced."""

    def test_all_reactions_are_balanced(self, glu_12345_emumap):
        """All EMU reactions should pass the atom balance check (built into the model)."""
        for size, reactions in glu_12345_emumap.emu_map.items():
            for reaction in reactions:
                # The EMUReaction model_validator already checks balance.
                # If we reach here, it passed. Just verify it's a valid EMUReaction.
                assert reaction.reaction_id
                assert reaction.emu_stoichiometry
                # Check that there are both reactants and products
                assert len(reaction.reactants) > 0
                assert len(reaction.products) > 0
