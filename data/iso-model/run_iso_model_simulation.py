"""Run miemu forward simulation for the iso-model and save MIDs to CSV."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from miemu.data_preparation import load_dataset_from_csv
from miemu.emu_algorithm import decompose_network
from miemu.fluxomics_data.emu import EMU
from miemu.forward_simulation import forward_simulation

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent / "data" / "iso-model"
OUT_DIR = Path(__file__).parent / "data" / "iso-model"

TARGET_EMUS = [
    EMU(id="B_123", compound="B", atom_number_input="123"),
    EMU(id="C_123", compound="C", atom_number_input="123"),
    EMU(id="D_1", compound="D", atom_number_input="1"),
    EMU(id="E_12", compound="E", atom_number_input="12"),
    EMU(id="G_12", compound="G", atom_number_input="12"),
    EMU(id="I_12", compound="I", atom_number_input="12"),
]

EXPERIMENTS = ["exp1", "exp2", "exp3", "exp4", "exp5"]


def main():
    model = load_dataset_from_csv(
        tracer_file=DATA_DIR / "tracers.csv",
        flux_measurement_file=DATA_DIR / "flux.csv",
        mid_measurement_file=DATA_DIR / "ms_measurements.csv",
        reaction_file=DATA_DIR / "reactions.csv",
    )

    all_mids = {}

    for target_emu in TARGET_EMUS:
        print(f"\n--- Decomposing from {target_emu.id} ---")
        emumap = decompose_network(target_emu, model.reaction_network)

        for exp_id in EXPERIMENTS:
            print(f"  Simulating {target_emu.id} for {exp_id}...")
            solved = forward_simulation(model, emumap, exp_id)
            for emu_id, mid_vec in solved.items():
                key = (exp_id, emu_id)
                if key not in all_mids:
                    all_mids[key] = mid_vec

    rows = []
    for (exp_id, emu_id), mid_vec in sorted(all_mids.items()):
        for m_idx, frac in enumerate(mid_vec):
            rows.append(
                {
                    "experiment_id": exp_id,
                    "emu_id": emu_id,
                    "mass_isotope": m_idx,
                    "mid": float(frac),
                }
            )

    df = pd.DataFrame(rows)
    out_path = OUT_DIR / "simulated_mids.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} MID rows to {out_path}")

    print("\n=== Sample MIDs (exp1) ===")
    for emu_id in sorted(
        [k for k in set(df[df.experiment_id == "exp1"].emu_id)
         if k.startswith(("B_", "C_", "D_", "E_", "G_", "I_"))]
    ):
        mid = df[(df.experiment_id == "exp1") & (df.emu_id == emu_id)]
        vals = ", ".join(f"{r.mid:.6f}" for _, r in mid.iterrows())
        print(f"  {emu_id}: [{vals}]")


if __name__ == "__main__":
    main()
