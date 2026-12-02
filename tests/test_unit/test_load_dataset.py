"""Tests for the top-level convenience API (load_dataset, etc.)."""

import warnings

import pytest

import miemu
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset

warnings.filterwarnings("ignore")


class TestLoadDataset:
    """Test miemu.load_dataset with directories and JSON files."""

    def test_load_from_directory_tca_cycle(self):
        """load_dataset should auto-discover CSVs from a directory."""
        ds = miemu.load_dataset("data/tca_cycle")
        assert ds is not None
        assert len(ds.reaction_network.reactions) == 8
        assert len(ds.tracers) == 2
        assert len(ds.flux_measurements) == 8
        assert len(ds.mid_measurements) == 4

    def test_load_from_directory_test_data(self):
        """load_dataset should work for the simple model."""
        ds = miemu.load_dataset("data/test_data")
        assert ds is not None
        assert len(ds.reaction_network.reactions) == 6

    def test_load_from_json(self):
        """load_dataset should accept a .json file path."""
        ds = miemu.load_dataset("data/tca_cycle/model.json")
        assert ds is not None
        assert len(ds.reaction_network.reactions) == 8

    def test_directory_equals_json(self):
        """CSV and JSON loading should produce equal datasets."""
        ds_csv = miemu.load_dataset("data/tca_cycle")
        ds_json = miemu.load_dataset("data/tca_cycle/model.json")
        assert ds_csv == ds_json

    def test_invalid_path_raises(self):
        """Non-existent path should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            miemu.load_dataset("data/nonexistent")

    def test_partial_load_missing_flux(self, tmp_path):
        """Loading without flux.csv should give 0 flux measurements."""
        import shutil

        # Copy only reactions and tracers
        shutil.copy("data/tca_cycle/reactions.csv", tmp_path / "reactions.csv")
        shutil.copy("data/tca_cycle/tracers.csv", tmp_path / "tracers.csv")

        ds = miemu.load_dataset(tmp_path)
        assert len(ds.flux_measurements) == 0
        assert len(ds.mid_measurements) == 0
        assert len(ds.tracers) == 2


class TestFluxomicsDatasetClassMethods:
    """Test FluxomicsDataset.from_directory and from_json."""

    def test_from_directory(self):
        """from_directory class method should work."""
        ds = FluxomicsDataset.from_directory("data/tca_cycle")
        assert ds is not None
        assert len(ds.reaction_network.reactions) == 8

    def test_from_json(self):
        """from_json class method should work."""
        ds = FluxomicsDataset.from_json("data/tca_cycle/model.json")
        assert ds is not None
        assert len(ds.reaction_network.reactions) == 8

    def test_from_directory_equals_from_json(self):
        """Both class methods should produce equal datasets."""
        ds_dir = FluxomicsDataset.from_directory("data/tca_cycle")
        ds_json = FluxomicsDataset.from_json("data/tca_cycle/model.json")
        assert ds_dir == ds_json


class TestTopLevelExports:
    """Test that key symbols are exported from miemu."""

    def test_all_exports_available(self):
        """All __all__ symbols should be importable."""
        for name in miemu.__all__:
            assert hasattr(miemu, name), f"miemu.{name} not found"

    def test_can_run_full_pipeline(self):
        """Full pipeline should work with top-level imports only."""
        ds = miemu.load_dataset("data/tca_cycle")
        target = miemu.EMU(
            id="Glu_12345", compound="Glu", atom_number_input="12345"
        )
        emumap = miemu.decompose_network(target, ds.reaction_network)
        solutions = miemu.forward_simulation(ds, emumap, "exp1")
        assert "Glu_12345" in solutions
        assert abs(solutions["Glu_12345"].sum() - 1.0) < 1e-10
