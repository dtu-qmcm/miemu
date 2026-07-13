"""Compare miemu and FreeFlux inverse fitting on the iso-model.

Pipeline (for each experiment exp1-exp5):
  1. Forward simulate MIDs from true fluxes (both tools)
  2. Inverse fit fluxes from simulated MIDs (each tool uses its own MIDs)
  3. Re-simulate MIDs from fitted fluxes (each tool uses its own)
  4. Save results to flux_comparison.csv and mid_comparison.csv

Usage:
  uv run python data/iso-model/run_fitting_comparison.py
"""

import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, tempfile, os, shutil

# === FreeFlux compatibility patches for modern numpy/scipy/pandas ===
if not hasattr(np, 'float'): np.float = float
if not hasattr(np, 'int'): np.int = int
if not hasattr(np, 'bool'): np.bool = bool
if not hasattr(np, 'object'): np.object = object
import scipy.linalg
if not hasattr(scipy.linalg, 'pinv2'): scipy.linalg.pinv2 = scipy.linalg.pinv
if not hasattr(pd.DataFrame, 'applymap'): pd.DataFrame.applymap = pd.DataFrame.map
_ov = pd.DataFrame.values.fget
pd.DataFrame.values = property(lambda s: _ov(s) if _ov(s).flags.writeable else _ov(s).copy())
import sys; sys.path.insert(0, '/Users/techen/Yo/MFA_software/freeflux/src')

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = ['exp1', 'exp2', 'exp3', 'exp4', 'exp5']


def prepare_freeflux_tsv(tmpdir):
    """Convert iso-model reactions.csv to FreeFlux TSV format."""
    rxn_df = pd.read_csv(os.path.join(DATA_DIR, 'reactions.csv'))
    lines = ["#reaction_ID\treactant_IDs(atom)\tproduct_IDs(atom)\treversibility"]
    for _, row in rxn_df.iterrows():
        rid = row['rxn_id']; eqn = str(row['rxn_eqn']).replace(' ', '')
        if '<->' in eqn:
            lhs, rhs = eqn.split('<->'); rev = 1
        elif '->' in eqn:
            lhs, rhs = eqn.split('->'); rev = 0
        else:
            continue
        def ps(s):
            t = []
            for x in s.split('+'):
                x = x.strip()
                if '(' in x:
                    c, a = x.split('('); t.append(f"{c}({a.rstrip(')')})")
                else:
                    t.append(x)
            return '+'.join(t)
        lines.append(f"{rid}\t{ps(lhs)}\t{ps(rhs)}\t{rev}")
    rxn_tsv = os.path.join(tmpdir, 'reactions.tsv')
    with open(rxn_tsv, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return rxn_tsv


REVERSIBLE_RXNS = ['v2', 'v3', 'v4', 'v5', 'v6']

def mm_to_ff(mm):
    ff = {}
    for k, v in mm.items():
        if k.endswith('_rev') and k[:-4] in REVERSIBLE_RXNS:
            ff[f"{k[:-4]}_b"] = v
        elif k in REVERSIBLE_RXNS:
            ff[f"{k}_f"] = v
        else:
            ff[k] = v
    return ff

def ff_to_mm(ff):
    mm = {}
    for k, v in ff.items():
        if k.endswith('_f') and k[:-2] in REVERSIBLE_RXNS:
            mm[k[:-2]] = v
        elif k.endswith('_b') and k[:-2] in REVERSIBLE_RXNS:
            mm[f"{k[:-2]}_rev"] = v
        else:
            mm[k] = v
    return mm


TARGET_EMUS_FF = {'B': '123', 'C': '123', 'D': '1', 'E': '12', 'G': '12', 'I': '12'}
TARGET_EMUS_MM = [
    ('B_123', 'B', '123'), ('C_123', 'C', '123'), ('D_1', 'D', '1'),
    ('E_12', 'E', '12'), ('G_12', 'G', '12'), ('I_12', 'I', '12'),
]


def ff_simulate(rxn_tsv, tmpdir, fluxes_mm):
    """Run FreeFlux forward simulation with miemu-format fluxes."""
    from freeflux import Model
    ff_fluxes = mm_to_ff(fluxes_mm)
    lines = ["#flux_ID\tvalue"]
    for rid, val in sorted(ff_fluxes.items()):
        lines.append(f"{rid}\t{val}")
    tsv = os.path.join(tmpdir, 'temp_fluxes.tsv')
    with open(tsv, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    m = Model('iso'); m.read_from_file(rxn_tsv)
    with m.simulator('ss') as sim:
        sim.set_target_EMUs(TARGET_EMUS_FF)
        sim.set_labeling_strategy('A', labeling_pattern=['110'], percentage=[1.0], purity=[1.0])
        sim.set_fluxes_from_file(tsv)
        sim.prepare()
        res = sim.simulate()
    return {eid: np.array(mid.value) for eid, mid in res._simulated_MDVs.items()}


def mm_simulate(fluxes_mm, exp_id):
    """Run miemu forward simulation with miemu-format fluxes."""
    import miemu
    d = miemu.load_dataset(DATA_DIR)
    mids = {}
    for emu_id, compound, atoms in TARGET_EMUS_MM:
        target = miemu.EMU(id=emu_id, compound=compound, atom_number_input=atoms)
        emumap = miemu.decompose_network(target, d.reaction_network)
        solutions = miemu.forward_simulation(d, emumap, exp_id, fluxes=fluxes_mm)
        mids[emu_id] = solutions[emu_id]
    return mids


def ff_fit(rxn_tsv, tmpdir, measured_mids, v1_flux):
    """Run FreeFlux inverse fitting."""
    from freeflux import Model
    lines = ["#fragment_ID\tmean\tsd"]
    for eid, mid in sorted(measured_mids.items()):
        lines.append(f"{eid}\t{','.join(f'{v:.10f}' for v in mid)}\t{','.join('0.001' for _ in mid)}")
    mdv_tsv = os.path.join(tmpdir, 'ff_mdv.tsv')
    with open(mdv_tsv, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    lines = ["#reaction_ID\tmean\tsd"]
    lines.append(f"v1\t{v1_flux}\t0.001")
    mflux_tsv = os.path.join(tmpdir, 'mflux.tsv')
    with open(mflux_tsv, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    m = Model('iso'); m.read_from_file(rxn_tsv)
    with m.fitter('ss') as fit:
        fit.set_target_EMUs(TARGET_EMUS_FF)
        fit.set_labeling_strategy('A', labeling_pattern=['110'], percentage=[1.0], purity=[1.0])
        fit.set_measured_MDVs_from_file(mdv_tsv)
        fit.set_measured_fluxes_from_file(mflux_tsv)
        for rid in m.reactions:
            fit.set_flux_bounds(rid, [-100, 100])
        fit.prepare()
        res = fit.solve(solver='slsqp')
    return ff_to_mm(dict(res.opt_total_fluxes))


def mm_fit(gt_fluxes, measured_mids, v1_flux, exp_id):
    """Run miemu inverse fitting."""
    import miemu
    from miemu.inverse_fitting import fit_fluxes
    from miemu.fluxomics_data.mid_measurement import MIDMeasurement, MIDMeasurementComponent

    ds = miemu.load_dataset(DATA_DIR)
    new_mids = []
    for emu_id, mid_vec in measured_mids.items():
        compound = emu_id.rpartition('_')[0]
        components = [MIDMeasurementComponent(
            mass_isotopomer_id=str(mi), measured_intensity=float(val), measured_std_dev=0.001
        ) for mi, val in enumerate(mid_vec)]
        new_mids.append(MIDMeasurement(
            experiment_id=exp_id, compound_id=compound, fragment_id=emu_id,
            measured_components=components,
        ))
    ds.mid_measurements = new_mids
    ds.flux_measurements = [fm for fm in ds.flux_measurements
                            if fm.experiment_id == exp_id and fm.reaction_id == 'v1']
    res = fit_fluxes(
        ds, target_emus=TARGET_EMUS_MM, experiment_id=exp_id,
        fit_measured_fluxes=True, ini_fluxes=gt_fluxes, tol=1e-6, max_iters=400,
    )
    return dict(res.opt_fluxes)


def main():
    tmpdir = tempfile.mkdtemp()
    rxn_tsv = prepare_freeflux_tsv(tmpdir)

    # Load all fluxes
    flux_df = pd.read_csv(os.path.join(DATA_DIR, 'flux.csv'))

    all_flux_rows = []
    all_mid_rows = []

    for exp_id in EXPERIMENTS:
        print(f"\n{'=' * 70}")
        print(f"Experiment: {exp_id}")
        print(f"{'=' * 70}")

        exp_df = flux_df[flux_df.experiment_id == exp_id]
        gt_fluxes = {r['rxn_id']: r['flux'] for _, r in exp_df.iterrows()}

        # 1. Forward simulation with TRUE fluxes
        print(f"  1. Forward simulation with TRUE fluxes...")
        sim_mid_freeflux = ff_simulate(rxn_tsv, tmpdir, gt_fluxes)
        sim_mid_miemu = mm_simulate(gt_fluxes, exp_id)
        print(f"     FreeFlux: {len(sim_mid_freeflux)} EMUs, miemu: {len(sim_mid_miemu)} EMUs")

        # 2. Inverse fitting
        print(f"  2. Inverse fitting...")
        fitted_flux_freeflux = ff_fit(rxn_tsv, tmpdir, sim_mid_freeflux, gt_fluxes['v1'])
        fitted_flux_miemu = mm_fit(gt_fluxes, sim_mid_miemu, gt_fluxes['v1'], exp_id)
        print(f"     Done")

        # 3. Re-simulate with fitted fluxes
        print(f"  3. Re-simulation with fitted fluxes...")
        re_sim_mid_freeflux = ff_simulate(rxn_tsv, tmpdir, fitted_flux_freeflux)
        re_sim_mid_miemu = mm_simulate(fitted_flux_miemu, exp_id)
        print(f"     Done")

        # 4. Collect flux rows
        all_rxns = sorted(set(list(gt_fluxes.keys())
                             + list(fitted_flux_freeflux.keys())
                             + list(fitted_flux_miemu.keys())))
        for rid in all_rxns:
            all_flux_rows.append({
                'experiment_id': exp_id,
                'reaction_id': rid,
                'true_flux': gt_fluxes.get(rid),
                'fitted_flux_miemu': fitted_flux_miemu.get(rid),
                'fitted_flux_freeflux': fitted_flux_freeflux.get(rid),
            })

        # 5. Collect MID rows
        all_emus = sorted(set(list(sim_mid_freeflux.keys()) + list(sim_mid_miemu.keys())))
        for emu_id in all_emus:
            sff = sim_mid_freeflux.get(emu_id)
            smm = sim_mid_miemu.get(emu_id)
            rff = re_sim_mid_freeflux.get(emu_id)
            rmm = re_sim_mid_miemu.get(emu_id)
            max_len = max(len(x) if x is not None else 0 for x in [sff, smm, rff, rmm])
            for mi in range(max_len):
                def gv(a, i):
                    return float(a[i]) if a is not None and i < len(a) else None
                all_mid_rows.append({
                    'experiment_id': exp_id,
                    'emu_id': emu_id,
                    'mass_isotopomer': mi,
                    'sim_mid_miemu': gv(smm, mi),
                    'sim_mid_freeflux': gv(sff, mi),
                    're_sim_mid_miemu': gv(rmm, mi),
                    're_sim_mid_freeflux': gv(rff, mi),
                })

    # Save
    flux_out = pd.DataFrame(all_flux_rows)
    flux_path = os.path.join(DATA_DIR, 'flux_comparison.csv')
    flux_out.to_csv(flux_path, index=False)
    print(f"\nSaved {len(flux_out)} rows to {flux_path}")

    mid_out = pd.DataFrame(all_mid_rows)
    mid_path = os.path.join(DATA_DIR, 'mid_comparison.csv')
    mid_out.to_csv(mid_path, index=False)
    print(f"Saved {len(mid_out)} rows to {mid_path}")

    shutil.rmtree(tmpdir, ignore_errors=True)
    print("\nDone.")


if __name__ == '__main__':
    main()
