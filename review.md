# EMU Implementation Review

A review of the `miemu` (Minimum Implementation of Elementary Metabolite Unit) package,
comparing against the FreeFlux implementation at `/Users/techen/Yo/MFA_software/freeflux`,
and assessing what remains before the EMU algorithm can run end-to-end.

---

## 1. Executive Summary

**Can you currently run the EMU algorithm to get from an experiment to fluxes, and reverse?**
**No.** Neither direction works end-to-end.

| Direction | Status | Why |
|---|---|---|
| Forward (fluxes → MIDs) | **Broken** | `forward_simulation.py:38-44` has a cascade bug: `emu_tracer_mid` is re-created inside the size loop on every iteration and the per-size `solution` is never stored back. The EMU algorithm requires cascading MIDs from larger EMU sizes down to smaller ones (the `Y` matrix for size *n* depends on solutions at size *n+1*). Only the largest size computes correctly. |
| Inverse (MIDs → fluxes) | **Not implemented** | `miemu/inverse_fitting.py` is 1 line (a module docstring). There is no objective function, no optimizer call, no residual computation, no null-space parameterization. |

What **does** work: EMU network decomposition (BFS), A/B/Y matrix construction
(sympy symbolic → numpy), and the data model layer (Pydantic v2). CSV/JSON input parsing
exists but is buggy (5 of 7 tests fail, JSON round-trip broken).

The package is a clean and well-structured foundation, but the algorithm half is
~25-30% complete relative to a full MFA toolkit such as FreeFlux.

---

## 2. Current Implementation Status

### 2.1 Component matrix

| Component | Status | Location | Notes |
|---|---|---|---|
| EMU network construction (BFS decomposition) | Implemented | `miemu/emu_algorithm.py:22` (`decompose_network`) | Walks the reaction adjacency matrix; handles equivalent EMUs (symmetry) at `:171-193`. Demonstrated on the TCA cycle in `_tutorial.ipynb` cells 17-19. |
| EMU balancing (steady-state solve) | Partial | `forward_simulation.py:154` (`solve_matrix`); `fluxomics_data/emu.py:152` (`create_emu_stoichiometry_matrix`) | Naive `inv(A) @ B @ Y`. No singularity handling beyond a bare `except`; no `pinv` / rank-deficient / least-squares fallback. |
| Forward: fluxes → MIDs | Partial (broken) | `forward_simulation.py:22-46` | Cascade between EMU sizes **not wired up** (bug at `:38-44`); only the largest size computes correctly. Returns only the last iteration's `solution`. |
| Inverse: MIDs → fluxes | Not implemented | `miemu/inverse_fitting.py:1` | Empty stub (module docstring only). |
| A / Y matrix construction | Implemented | `forward_simulation.py:49` (`process_and_split_matrix`), `:163` (`create_mid_matrix`); `fluxomics_data/emu.py:152` | SymPy symbolic fluxes converted to numpy. `Y` matrix built from tracers with convolution for combined `" * "` EMU products. |
| Input parsing | Implemented (buggy) | `miemu/data_preparation.py:28-363` | `parse_reaction_equation` (`:153`), `parse_reaction_table` (`:237`), `parse_tracer_table` (`:28`), `parse_flux_measurements` (`:80`), `parse_mid_measurements` (`:110`), `load_dataset_from_csv` (`:287`), JSON round-trip (`:330`, `:346`). Stray `print` statements; JSON round-trip fails. |
| Isotopomer / EMU transforms | Partial | `reaction.py:134` (`AtomPattern.pattern_tuple`); `fluxomics_data/emu.py:50` (`EMU.atom_number/size`); `tracer.py:67` (`Tracer.get_mdv`), `:164` (`get_compound_mid`); `forward_simulation.py:230` (`calculate_tracer_mid`) | Core utilities only. No canonical isotopomer ↔ EMU transformation matrix; no MDV ↔ MID general utility. |
| Measurement processing (MS) | Partial | `mid_measurement.py`; `data_preparation.py:110` | MS MID data modeled and parsed. **No MS/MS** (no parent/daughter fragmentation, no positional isotopomers from tandem MS). |
| Natural isotope abundance correction | Not implemented | — | No code, no grep hits for `natural|correction|iso_corr`. |
| Objective / optimization / fitting | Not implemented | — | `inverse_fitting.py` is empty. No objective, no optimizer, no residuals, no `scipy.optimize` anywhere. |
| Linear EMU lumping | Not implemented | — | FreeFlux has `_lump_linear_EMUs` (`model.py:765`); you do not. |
| Null-space / free-flux parameterization | Not implemented | — | FreeFlux uses free fluxes `u` spanning `null(S)` (`utils.py:61`); you have nothing. |
| Confidence intervals / chi² / sensitivity | Not implemented | — | — |
| INST (time-resolved) MFA | Not implemented | — | FreeFlux has full ODE-via-matrix-exponential pipeline (`utils.py:715`). |
| FBA / FVA | Not implemented | — | FreeFlux uses Pyomo + GLPK (`solver/lpsolver.py:103`). |
| CLI / entry points | Not implemented | — | No `argparse`/`click`/`typer`, no `[project.scripts]`. README references `prepare_data.py`, `sample.py`, `investigate.ipynb` that **do not exist**. |
| Tests | Partial (5 of 7 fail) | `tests/test_unit/`, `tests/test_integration/` | Only data-model construction is tested. **Zero coverage** on the algorithm functions (`decompose_network`, `forward_simulation`, matrix math). |
| Documentation | Minimal | `README.md` (20 lines); `tutorial.ipynb`, `_tutorial.ipynb`, `miemu/test.ipynb` | Notebooks partially broken (e.g., `tutorial.ipynb` cell 19 imports a non-existent `_solve_matrix`; `_tutorial.ipynb` cell 19 has an incomplete function body). |

### 2.2 Data model layer (`miemu/fluxomics_data/`)

This is the strongest part of the package. Pydantic v2 models with validators:

| Model | File | Notes |
|---|---|---|
| `Compound` | `compound.py:16` | id, name, formula, carbon_label, fragment_id, m_z, symmetry |
| `Reaction` | `reaction.py:20` | stoichiometry property, `check_atom_balance` validator |
| `AtomPattern` | `reaction.py:105` | pattern_string validation, `pattern_tuple` computed |
| `ReactionNetwork` | `reaction_network.py:21` | `reaction_adjacency_matrix()` method (decorator commented out — see bugs) |
| `EMU` | `fluxomics_data/emu.py:10` | atom_number, size computed |
| `EMUReaction` | `fluxomics_data/emu.py:69` | `check_emu_balance`, `flux_symbol`, reactants/products |
| `EMUMap` | `fluxomics_data/emu.py:133` | `create_emu_stoichiometry_matrix`, `_update_flux_ratios` |
| `FluxMeasurement` | `flux_measurement.py:8` | experiment_id, reaction_id, replicate, measured_flux, measurement_error |
| `MIDMeasurement` | `mid_measurement.py:68` | `normalize_components` validator |
| `Tracer` / `TracerExperiment` | `tracer.py:16`, `:75` | Schema mismatches with tests and `model.json` (see bugs) |
| `FluxomicsDataset` | `fluxomics_dataset.py:14` | Container; `check_unique_replicates` validator is logically broken |

---

## 3. Critical Bugs

Numbered by severity (highest leverage first).

1. **Forward simulation cascade bug** — `miemu/forward_simulation.py:38-44`
   `emu_tracer_mid = {}` is re-created inside the size loop and the per-size `solution` is
   never stored back into `emu_tracer_mid`. The EMU cascade (size *n+1* → size *n*) is
   therefore not wired up. **Fix:** move the `emu_tracer_mid = {}` initialization above the
   loop, and merge each iteration's `solution` into `emu_tracer_mid` before the next
   iteration. Also return the merged dict, not just the last iteration's solution.

2. **Empty `miemu/inverse_fitting.py`** — 1 line (docstring only).
   This is the entire "experiment → fluxes" half of the tool. Nothing to fix; needs to be
   written from scratch (see roadmap).

3. **Dead stub file `miemu/emu.py`** — 109 lines of stubs
   (`EMUTransition`/`EMUReaction` empty classes, `determine_emus` returns `[]`,
   `emu_simulate` has no body). It imports from the **older conflicting**
   `fluxomics_data/emu_map.py`, not the working `fluxomics_data/emu.py`. It is never
   imported anywhere. **Fix:** delete the file.

4. **Conflicting `EMUReaction` / `EMUMap` definitions**
   - `fluxomics_data/emu.py:69,133` — working version, used by `emu_algorithm.py`.
   - `fluxomics_data/emu_map.py:11` — older version, different schema
     (`emu_size`, `reaction`, `stoichiometry`, `atom_transition`); `calculate_mid`
     returns `self` (no-op). Only the dead `miemu/emu.py` imports it.

   **Fix:** delete `fluxomics_data/emu_map.py`.

5. **`reaction_adjacency_matrix` decorator commented out** — `reaction_network.py:115`
   It's a method requiring `()`, but `tests/test_unit/test_reaction_network.py:64` calls it
   as a property (`rn.reaction_adjacency_matrix.loc[...]`), causing
   `AttributeError: 'function' object has no attribute 'loc'`. The reversible-reaction
   branch is also commented out (`:166-179`), so `_rev` reactions are only populated
   during CSV parsing (`data_preparation.py:269-278`).

   **Fix:** either uncomment `@property` and update the test to call with `()`, or fix
   the test. Also restore the `_rev` branch.

6. **`Tracer` schema mismatches** — `tracer.py`
   - `Tracer.atom_mdv` is required (`:45`) but `tests/test_unit/test_tracer.py`,
     `test_tracer_experiment.py`, and `data/test_data/model.json` all omit it →
     validation failures.
   - `TracerExperiment` requires `tracers` + `tracer_ratios` (`:93-94`), but tests
     provide `tracer_id`/`enrichment` and `model.json` uses `tracer_enrichments`
     (a list, not a dict).
   - `tracer.py:124` `add_tracer` writes to `self.tracer_enrichments`, which doesn't
     exist (the field is `tracer_ratios`) → `AttributeError` if called.

   **Fix:** pick one schema and align the model, tests, and `model.json` fixtures.

7. **JSON round-trip fails** — `data_preparation.py:330,346` + `data/test_data/model.json`
   `import_fluxomics_dataset_from_json` fails because `model.json` uses
   `tracer_enrichments` (not `tracer_ratios`), as a list (not a dict), and omits
   `atom_mdv`. The integration test
   `tests/test_integration/test_load_data.py:19` is currently failing for this reason.

8. **`check_unique_replicates` validator is logically broken** — `fluxomics_dataset.py:91`
   `experiment_replicates` is reset inside the loop so it never accumulates. The `TODO`
   comment also notes `rxn_id is not unique`.

9. **README/Makefile reference non-existent files**
   `README.md:10-12` and `Makefile:42-44` reference `miemu/prepare_data.py`,
   `miemu/sample.py`, and `miemu/investigate.ipynb`. None exist. `make analysis` would
   fail. **Fix:** either create the files or remove the references.

10. **Stray `print` statements** in `data_preparation.py` at lines 226, 233, 260, 318.
    **Fix:** remove or convert to logging.

11. **Missing `__init__.py` files** in `miemu/fluxomics_data/`, `tests/`,
    `tests/test_unit/`, `tests/test_integration/`. Currently relies on pytest's
    `--import-mode=importlib` (configured in `pyproject.toml`). Not strictly broken but
    fragile. **Fix:** add `__init__.py` files.

12. **`packages` declaration in `pyproject.toml`** lists only `["miemu"]`, which may
    exclude `miemu.fluxomics_data` and `tests` from packaging. **Fix:** use
    `find:` auto-discovery or list all packages explicitly.

13. **Unused dependencies** — `cmdstanpy`, `arviz`, `pandera`, `scikit-learn` are listed
    in `pyproject.toml:14-26` but imported nowhere in `miemu/`. `scipy` is listed but the
    forward sim uses `numpy.linalg`, not `scipy`. The `cmdstanpy`/`arviz` deps suggest a
    Bayesian inference direction was planned but never started. **Fix:** remove unused
    deps or wire them in.

---

## 4. Gap Analysis vs FreeFlux

FreeFlux source: `/Users/techen/Yo/MFA_software/freeflux/src/freeflux/` — ~7,680 lines
across 20 Python files.

### 4.1 Component-by-component comparison

| Component | `miemu` | FreeFlux | Gap |
|---|---|---|---|
| EMU decomposition (BFS) | ✓ `emu_algorithm.py:22` | ✓ `model.py:593` (`_BFS`) | Roughly equivalent. FreeFlux supports `n_jobs` parallelism (`model.py:1003`). |
| Linear EMU lumping | ✗ | ✓ `model.py:765` (`_lump_linear_EMUs`) | Missing. Required for the Antoniewicz 2007 optimization. |
| Equivalent-EMU combining | Partial `emu_algorithm.py:171` | ✓ `model.py:816` (`_combine_equivalent_EMUs`) | FreeFlux averages columns/rows; yours handles it in decomposition but not as a separate matrix op. |
| A/B matrix construction | ✓ sympy | ✓ lambdify `utils.py:473` | Roughly equivalent. FreeFlux also computes **derivatives** of A/B w.r.t. free fluxes (`utils.py:299,355`). |
| Substrate MDV | ✓ single tracer `forward_simulation.py:230` | ✓ multi-tracer mixtures `mdv.py:341` (`get_substrate_MDV`) | FreeFlux supports mixed tracers, purity, natural remainder. Yours is simpler. |
| `X = A⁻¹BY` steady-state solve | ✓ (cascade broken) | ✓ `utils.py:615` (`_calculate_MDVs`) | FreeFlux uses `pinv2`, propagates downstream via `ChainMap`. Yours is broken (see bug #1). |
| Natural isotope abundance correction | ✗ | ✓ `mdv.py:219` (`correct_for_natural_abundance`) — multi-element C,H,N,O,Si,S | Missing. |
| Inoculum correction | ✗ | ✓ `mdv.py:237` (`correct_for_inoculum`) | Missing. |
| MDV convolution | ✓ `forward_simulation.py:210` | ✓ `mdv.py:120,447` (`conv`, `__mul__`) | Yours is inline; FreeFlux's is a tested utility with `diff_conv` for derivatives. |
| Natural MDV | ✗ | ✓ `mdv.py:310` (`get_natural_MDV`) | Missing. |
| Null-space / free-flux parameterization | ✗ | ✓ `utils.py:61` (`_calculate_null_space`) | Missing. FreeFlux reduces dimensionality by parameterizing total fluxes as `v_total = N @ u`. |
| Transform matrix (total → net) | ✗ | ✓ `utils.py:67` (`_calculate_transform_matrix`) | Missing. |
| Stoichiometric constraints | ✗ | ✓ `nlpsolver.py:176` | Missing. |
| Objective function | ✗ | ✓ `nlpsolver.py:97` weighted SSR | Missing. |
| Analytical gradient | ✗ | ✓ `nlpsolver.py:123` chain rule + `diff_conv` | Missing. |
| Gauss-Newton Hessian | ✗ | ✓ `nlpsolver.py:150` | Missing. |
| NLP solver (SLSQP / ralg) | ✗ | ✓ `nlpsolver.py:222,240` | Missing. |
| Confidence intervals (local) | ✗ | ✓ `stats.py:217` (Hessian + t-dist) | Missing. |
| Confidence intervals (Monte Carlo) | ✗ | ✓ `fit.py:645` (parallel `Pool`) | Missing. |
| Chi² test | ✗ | ✓ `stats.py:17` | Missing. |
| Contribution / sensitivity | ✗ | ✓ `stats.py:410,436` | Missing. |
| INST (time-resolved) MFA | ✗ | ✓ `utils.py:715` (matrix-exponential ODE) | Missing entirely. FreeFlux has full simulate + fit pipelines. |
| FBA / FVA | ✗ | ✓ `solver/lpsolver.py:103` (Pyomo + GLPK) | Missing. |
| Input formats | CSV + JSON | TSV + XLSX | Different. FreeFlux supports Excel. |
| Data model | Pydantic v2 (validated, typed) | ad-hoc classes | **Yours is cleaner.** FreeFlux's `Model` is a 1082-line god-object. |
| CLI | ✗ | ✗ | Neither has one. Both are Python APIs. |
| Tests | 5/7 pass; zero algorithm coverage | No automated tests (validation via docs notebooks only) | Both weak. FreeFlux has hardcoded expected outputs in docs notebooks. |
| Real-world models | toy (5 rxn) + TCA (7 rxn) | toy + E. coli + Synechocystis | FreeFlux ships more fixtures. |

### 4.2 Scale comparison

| Metric | `miemu` | FreeFlux |
|---|---|---|
| Meaningful source LOC | ~2,000 | ~7,680 |
| Python files | ~15 | 20 |
| Test files | 6 (5 failing) | 0 (docs notebooks only) |
| Organism models shipped | 2 (toy + TCA) | 3 (toy + E. coli + Synechocystis) |
| Algorithmic scope | decomposition + matrix scaffolding | full SS + INST + FBA pipeline |

**Rough completeness estimate:**
- On the **full MFA toolkit** (SS + INST + FBA + CIs): ~25-30% complete.
- On **EMU forward simulation alone** (decomposition + matrices + cascade solve): ~50%
  complete (cascade bug + missing lumping + missing natural correction).
- On **inverse fitting** (experiment → fluxes): 0% complete.

---

## 5. Strategic Recommendation

Given the stated goal is an **educational / learning tool**, the recommendation is:
**continue, but with a deliberately scoped roadmap, not feature parity with FreeFlux.**

### 5.1 Value of continuing (despite FreeFlux existing)

1. **Modern architecture.** Pydantic v2 data model with validators and computed fields
   is materially cleaner than FreeFlux's ad-hoc class structure. FreeFlux's `Model`
   (`core/model.py`, 1082 lines) is a god-object that mixes network state, decomposition,
   and factory methods. `miemu` separates the data model (`fluxomics_data/`) from the
   algorithm layer (`emu_algorithm.py`, `forward_simulation.py`). This is genuinely
   better for understanding and extension.

2. **Transparency for learning.** FreeFlux is dense: `utils/utils.py` (919 lines) mixes
   null-space, derivatives, MDV solving, Monte Carlo, and INST ODE integration in one
   `Calculator` class. `miemu`'s functions are short and individually readable. For
   teaching the EMU algorithm (Antoniewicz 2007), `miemu` is closer to "minimum
   implementation" than FreeFlux is.

3. **SymPy-first matrix construction.** `miemu` builds the stoichiometry matrix as a
   SymPy symbolic object and substitutes fluxes at solve time. FreeFlux uses `lambdify`
   to compile once. Both are valid; the symbolic-first approach is more inspectable
   (you can `pprint` the matrix before substitution), which is valuable for learning.

4. **Foundation for novelty.** `pyproject.toml` lists `cmdstanpy` and `arviz` as
   dependencies — suggesting a Bayesian MFA direction was planned. FreeFlux has **no
   Bayesian inference**. If Bayesian flux estimation (posterior distributions rather
   than point estimates + CIs) is the eventual goal, this is a real differentiator and
   `miemu`'s clean data model is the right foundation.

5. **License gap (potential).** FreeFlux is GPL-3.0 (copyleft). If at any point the
   project becomes something you want to redistribute under a permissive license, a
   from-scratch MIT/Apache implementation fills a real ecosystem gap. (You indicated the
   license is currently undecided; this is a future option, not a current driver.)

### 5.2 Honest caveats

- **Significant effort to feature parity.** Matching FreeFlux's SS fitting + CIs alone
  is probably 1,500-2,000 lines of additional code (objective, gradient, Hessian,
  solver, null-space, constraints, statistics). Matching INST and FBA would be a similar
  amount again.
- **You are starting from ~30% on the algorithm side.** The data model is solid; the
  algorithm half is not.
- **FreeFlux already works end-to-end** with real organism models. If the goal were
  "do MFA on my experiment next week," the answer would be "use FreeFlux." Since the
  goal is learning/educational, the answer is "continue `miemu`, scope it carefully."

### 5.3 Suggested scope (educational focus)

**In scope** (matches the "minimum implementation" name):
- SS forward simulation (fluxes → MIDs), fixed and working end-to-end.
- SS inverse fitting (MIDs → fluxes) with a simple SLSQP objective.
- Natural isotope abundance correction (needed for any real MS data).
- The toy TCA model as the canonical example.

**Explicitly out of scope** (defer until the core is solid):
- INST (time-resolved) MFA.
- FBA / FVA.
- MS/MS.
- Monte Carlo confidence intervals.
- Multiple organism models.

This is a tractable scope that delivers a working, educational EMU tool without
attempting to replicate FreeFlux feature-for-feature.

---

## 6. Reusable Test Cases from FreeFlux

### 6.1 License note

FreeFlux is licensed under **GPL-3.0** (see `freeflux/LICENSE` and `setup.cfg:18`).
GPL-3.0 is copyleft: you may use, modify, and redistribute it, but any derivative work
that is distributed must also be GPL-3.0 with source code provided.

- **For internal validation use** (running FreeFlux's test cases as fixtures inside
  `miemu`'s test suite, without redistributing them): **fine.** You indicated the
  project is currently internal-only, so this is the current situation.
- **For bundling into a permissively-licensed redistribution** (MIT/Apache): would
  trigger GPL-3.0 obligations on the whole project. The factual data (stoichiometry,
  measurements) is arguably not copyrightable, but the safe interpretation is that the
  collection is GPL-licensed. If you later decide to redistribute under a permissive
  license, re-derive the toy model from the literature (Antoniewicz 2007) rather than
  copying FreeFlux's TSVs.

### 6.2 Prioritized validation cases

Listed in priority order (most useful first).

#### Case 1: MDV math (deterministic, no solver needed)
**Source:** `/Users/techen/Yo/MFA_software/freeflux/docs/source/mdv.ipynb`

Pure MDV operations with hardcoded expected outputs. Best for unit-testing the MDV /
convolution / correction utilities you'll need to implement anyway.

| Operation | Input | Expected output |
|---|---|---|
| MDV creation + normalization | `MDV([0.1121, 0.4252, 0.3153, 0.1254, 0.0220])` | `MDV([0.112, 0.425, 0.315, 0.125, 0.022])` |
| Fractional labeling | `mdv_oaa.fl` | `0.38` |
| MDV convolution | `conv(MDV([0.1121,0.4252,0.3153,0.1254,0.0220]), MDV([0.2312,0.7423,0.0265]))` | `MDV([0.026, 0.182, 0.391, 0.274, 0.107, 0.02, 0.001])` |
| Natural abundance correction | `MDV([0.3711,0.3211,0.2348,0.0561,0.0169]).correct_for_natural_abundance({'C':8,'H':26,'O':1,'N':1,'Si':2})` | `MDV([0.479, 0.321, 0.2, 0.001, 0.0])` |
| Inoculum correction | `mdv_oaa.correct_for_inoculum(0.01)` | `MDV([0.104, 0.429, 0.318, 0.127, 0.022])` |
| Natural MDV | `get_natural_MDV(4)` | `MDV([0.958, 0.041, 0.001, 0.0, 0.0])` |
| Substrate MDV | `get_substrate_MDV([1,2], ['01','11'], [0.25,0.25], [1,1])` | `MDV([0.489, 0.258, 0.253])` |

#### Case 2: SS MDV simulation (toy model, full EMU forward pipeline)
**Source:** `/Users/techen/Yo/MFA_software/freeflux/docs/source/ss_simulating.ipynb`

Tests the full forward simulation: decomposition, lumping, equivalent-EMU combining,
A/B matrix construction, substrate MDV, `X = A⁻¹BY`. Deterministic given fluxes.

**Input:** toy `reactions.tsv` + fluxes `{v1:10, v2:10, v3:5, v4:5, v5:5, v6_f:12.5, v6_b:7.5, v7:5}` + AcCoA labeling `['01','11'] @ [0.25,0.25]`, purity `[1,1]`.

**Target EMUs:** `Glu_123`, `Glu_12345`, `AKG_23`, `Cit_12345`.

| EMU | Expected MID |
|---|---|
| `Glu_123` | `MDV([0.671, 0.21, 0.102, 0.017])` |
| `Glu_12345` | `MDV([0.328, 0.276, 0.274, 0.088, 0.03, 0.004])` |
| `AKG_23` | `MDV([0.693, 0.262, 0.044])` |
| `Cit_12345` | `MDV([0.328, 0.276, 0.274, 0.088, 0.03, 0.004])` |

Note: `Glu_12345` simulated = `measured_MDVs.tsv` value, confirming the synthetic data
is self-consistent.

#### Case 3: SS flux fitting (toy model, full optimization)
**Source:** `/Users/techen/Yo/MFA_software/freeflux/docs/source/ss_fitting.ipynb`

Tests the full inverse pipeline: NLP fitting with SLSQP, null-space parameterization,
gradient, Hessian, CI estimation, contribution/sensitivity.

**Input:** toy model + `measured_MDVs.tsv` + `measured_fluxes.tsv` + bounds `[-100,100]`.

| Quantity | Expected |
|---|---|
| `optimization_successful` | `True` |
| `opt_objective` | `0.002` |
| `opt_net_fluxes` | v1:10.0, v2:10.0, v3:4.993, v4:5.007, v5:5.007, v6:5.007, v7:4.993 |
| `opt_total_fluxes` | v1:10.0, v2:10.0, v3:4.993, v4:5.007, v5:5.007, v6_f:69.119, v6_b:64.112, v7:4.993 |
| CI (net, 0.95) | v1:[8.758,11.242], v2:[8.758,11.242], v3:[4.309,5.677], v4-v6:[4.321,5.693], v7:[4.309,5.677] |

**Caveat:** optimization results vary slightly across scipy versions and initial guesses.
Use a tolerance (e.g., `rtol=1e-2`) when asserting.

#### Case 4: Toy model fixture (smallest, TSV)
**Source:** `/Users/techen/Yo/MFA_software/freeflux/models/toy/`

7-reaction TCA-cycle subset with symmetric metabolites (`Suc(abcd,dcba)`,
`Fum(abcd,dcba)`). Files:
- `reactions.tsv` — reactions with atom mappings (e.g., `OAA(abcd)+AcCoA(ef)->Cit(dcbfea)`).
- `fluxes.tsv` — ground-truth total fluxes.
- `measured_fluxes.tsv` — `{v1: mean 10, sd 1}`.
- `measured_MDVs.tsv` — `{Glu_12345: [0.328,0.276,0.274,0.088,0.03,0.004], sd 0.01}`.
- `measured_inst_MDVs.tsv` — Glu_12345 time-course at `t=0,0.1,0.2,0.5,1,2`.
- `concentrations.tsv` — OAA:0.1, Cit:5, AKG:0.3, Suc:1, Fum:0.2, Glu:0.5.

This is the ideal single fixture for the educational scope. Convert to your CSV format
and ship under `data/test_data/` or `data/tca_cycle/`.

#### Case 5: E. coli synthetic data (regression check, larger)
**Source:** `/Users/techen/Yo/MFA_software/freeflux/models/ecoli/synthetic_data/`

Ground-truth fluxes for a larger model. Fitted fluxes should recover them. Useful as a
regression check once the inverse fitter is working. Less useful for unit tests (slower,
less deterministic).

### 6.3 Recommended test extraction approach

1. Start with **Case 1** (MDV math) — these are pure functions, deterministic, and
   exercise the utilities you'll need to implement anyway (convolution, natural
   correction, substrate MDV). Port the expected values into `tests/test_unit/`.
2. Then **Case 2** (SS simulation) — this is the canonical end-to-end forward test.
   Port the toy model fixture (Case 4) into `data/test_data/`, then write an integration
   test that loads it, runs `forward_simulation`, and asserts the 4 expected EMU MIDs.
3. Defer **Case 3** (SS fitting) until the inverse fitter exists.
4. Defer **Case 5** (E. coli) until the fitter is robust.

---

## 7. Recommended Roadmap

Prioritized by leverage (highest value per unit effort first).

### Phase 1: Fix what's there (unblocks everything)

1. **Fix the forward simulation cascade bug** (`forward_simulation.py:38-44`).
   Move `emu_tracer_mid = {}` above the loop; merge each `solution` back; return the
   merged dict. **This single fix unblocks forward simulation end-to-end.**

2. **Delete the dead stub `miemu/emu.py`** (109 lines) and the conflicting
   `fluxomics_data/emu_map.py` (104 lines). Keep the working `fluxomics_data/emu.py`.

3. **Fix the 7 failing tests.** Pick one `Tracer` / `TracerExperiment` schema and align
   the model (`tracer.py`), tests, and `model.json` fixtures. Uncomment the
   `reaction_adjacency_matrix` decorator (or fix the test to call it as a method).
   Restore the `_rev` branch in `reaction_network.py:166-179`.

4. **Fix the JSON round-trip** (`data_preparation.py:330,346`). Update
   `data/test_data/model.json` to match the chosen schema.

5. **Remove stray `print` statements** in `data_preparation.py` (lines 226, 233, 260,
   318). Add `__init__.py` files.

6. **Remove or wire in unused deps** (`cmdstanpy`, `arviz`, `pandera`,
   `scikit-learn`). If Bayesian MFA is a real goal, leave `cmdstanpy`/`arviz` and add a
   note in the README.

### Phase 2: Make forward simulation correct

7. **Port FreeFlux test Case 2** (SS simulation, 4 EMU MIDs) as an integration
   regression test against the toy model. This gives a clear pass/fail signal for the
   forward pipeline.

8. **Implement natural isotope abundance correction.** Port from
   `freeflux/src/freeflux/core/mdv.py:219` (`correct_for_natural_abundance`) and
   `:195` (`_correction_matrix`). Support at least C and H; ideally the full
   `{C, H, N, O, Si, S}` table from `mdv.py:20` (`natAbuns`). Validate against Case 1
   expected outputs.

9. **Implement `get_natural_MDV`** and `get_substrate_MDV` as utilities. Port from
   `mdv.py:310,341`. Validate against Case 1 expected outputs.

10. **Add multi-tracer substrate MDV** (mixed labeling patterns with purity). Port
    from `mdv.py:341`.

11. **Make the linear solve robust.** Replace `inv(A) @ B @ Y` with `pinv2` (or
    `lstsq`) and handle rank-deficient cases. FreeFlux uses `pinv2` at `utils.py:615`.

12. **Add linear EMU lumping** (Antoniewicz 2007 optimization). Port from
    `model.py:765` (`_lump_linear_EMUs`). Combines sequential single-substrate
    reactions into lumped EMUs.

### Phase 3: Inverse fitting (experiment → fluxes)

13. **Implement null-space / free-flux parameterization.** Port from
    `utils.py:61` (`_calculate_null_space`) and `:67`
    (`_calculate_transform_matrix`). This reduces the dimensionality and enforces
    stoichiometric consistency.

14. **Implement the objective function.** Weighted sum of squared residuals:
    `obj = (x_sim - x_exp)ᵀ Σ_x⁻¹ (x_sim - x_exp) + (v_sim - v_exp)ᵀ Σ_v⁻¹ (v_sim - v_exp)`.
    Port from `nlpsolver.py:97`.

15. **Wire up SLSQP** (`scipy.optimize.minimize(method='SLSQP')`). Add flux-bound
    constraints. Port from `nlpsolver.py:222`.

16. **Port FreeFlux test Case 3** (SS fitting) as an integration regression test.
    Assert recovered fluxes within `rtol=1e-2`.

### Phase 4: Derivatives and confidence intervals (optional for educational scope)

17. **Analytical gradient** via chain rule through EMU matrices. Port from
    `nlpsolver.py:123` and `utils.py:654` (`_calculate_MDVs_and_derivatives_p`).
    Requires `diff_conv` (`mdv.py:470`) for convolved-source derivatives.

18. **Gauss-Newton Hessian** `H = Jᵀ Σ⁻¹ J`. Port from `nlpsolver.py:150`.

19. **Local confidence intervals** via `pinv2(H)` + t-distribution. Port from
    `stats.py:217`.

20. **Chi² test.** Port from `stats.py:17`.

### Explicitly deferred

- INST (time-resolved) MFA — significant additional scope (matrix-exponential ODE,
  concentration parameters, time-course fitting). FreeFlux's `utils.py:715` is the
  reference.
- FBA / FVA — requires LP solver (Pyomo + GLPK or `scipy.optimize.linprog`).
- MS/MS — fragmentation modeling.
- Monte Carlo CIs — requires parallel sampling.
- Multiple organism models — E. coli, Synechocystis.

---

## 8. JAX Investigation: Rewriting the EMU Algorithm with JAX

### 8.1 How FreeFlux uses JAX today

FreeFlux uses JAX in a **limited, optional way** — only for auto-differentiation of the
A/B/M matrices w.r.t. fluxes and concentrations. The pattern is:

```python
# freeflux/src/freeflux/utils/utils.py:16-23
try:
    import jax.numpy as jnp
    from jax import config, jacfwd
    config.update('jax_platform_name', 'cpu')
except ModuleNotFoundError:
    JAX_INSTALLED = False
else:
    JAX_INSTALLED = True
```

At `utils.py:332-341`, SymPy builds the symbolic A/B matrices, then `lambdify` with
`modules='jax'` converts them to JAX-traceable functions, and `jacfwd` computes the
Jacobian w.r.t. each flux:

```python
if JAX_INSTALLED:
    lambA = lambdify(symbols(fluxids), matA, modules='jax')
    matrix_A_der = np.array(
        jacfwd(lambA, range(len(fluxids)))(*jnp.ones(len(fluxids)))
    )
else:
    # Fallback: SymPy derive_by_array
    matrix_A_der = np.array(derive_by_array(matA, symbols(fluxids)), dtype=float)
```

**Key observation:** FreeFlux does NOT use JAX for the actual simulation (matrix solve,
ODE integration). Those still use `numpy`/`scipy` (`pinv2`, `expm`). JAX is purely an
optional accelerator for gradient computation. If JAX is not installed, SymPy's
`derive_by_array` provides the same result (slower, and only for small matrices).

### 8.2 What JAX would unlock for `miemu`

JAX offers four capabilities that are directly relevant to the EMU pipeline:

| Capability | JAX API | EMU application |
|---|---|---|
| **Auto-differentiation** | `jax.grad`, `jax.jacfwd` | Automatic gradient of the objective function `f(u) = ||X_sim(u) - X_meas||²` through the **entire** forward simulation (matrix inverse, convolution, size cascade). Eliminates ~200 lines of manual chain-rule code (`diff_conv`, `_calculate_MDVs_and_derivatives_p` in freeflux). |
| **JIT compilation** | `jax.jit` | Compile the entire forward simulation (all EMU sizes, A⁻¹BY cascade) into a single optimized XLA kernel. 10-100× speedup for large networks (E. coli scale). |
| **Vectorization / batching** | `jax.vmap` | Batch Monte Carlo CI sampling (thousands of perturbed simulations in parallel), or batch over multiple tracer experiments simultaneously. |
| **GPU / TPU acceleration** | `jax.device_array` | Run large-scale MFA on accelerators. Relevant for genome-scale models or large Monte Carlo runs. |

The **most transformative** benefit is auto-differentiation. In FreeFlux, computing
gradients for the optimizer requires:
1. `_calculate_matrix_A_and_B_derivatives_v` (`utils.py:299`) — derivative of A/B w.r.t. each total flux.
2. `_calculate_matrix_As_and_Bs_derivatives_u` (`utils.py:355`) — chain through null space.
3. `diff_conv` (`mdv.py:470`) — derivative of MDV convolution.
4. `_calculate_MDVs_and_derivatives_p` (`utils.py:654`) — chain rule: `Xder = Ainv @ (Bder@Y + B@Yder - Ader@X)`.

That's ~200 lines of dense derivative code. With JAX, the entire forward simulation
becomes a pure function `X_sim = forward(fluxes, network, tracers)`, and
`jax.jacfwd(forward)(fluxes)` gives the gradient **for free**. This is the single biggest
argument for a JAX rewrite.

### 8.3 Four architecture options

#### Option A: JAX as optional accelerator (FreeFlux's approach)

Keep numpy/sympy as the core. Add JAX only for `jacfwd`-based gradient computation when
available.

```python
try:
    import jax.numpy as jnp
    from jax import jacfwd
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
```

| Pro | Con |
|---|---|
| Minimal disruption to existing code | Limited benefit (only gradients accelerated) |
| Optional dependency (numpy fallback) | Simulation itself still slow for large networks |
| Familiar numpy API | Two code paths to maintain |
| Easy to adopt incrementally | Doesn't unlock `jit`, `vmap`, or GPU |

**Effort:** Low (1-2 days). Drop-in for the inverse-fitting gradient path.

#### Option B: Full JAX rewrite

Rewrite the entire EMU pipeline — decomposition output, matrix construction, forward
simulation, and inverse fitting — as pure JAX functions.

```python
import jax
import jax.numpy as jnp

def forward_simulation(fluxes, A_matrices, B_matrices, substrate_mdvs):
    """Pure function: fluxes -> simulated MIDs, fully differentiable."""
    mdv_solutions = {}
    for size in sorted(A_matrices):
        A = A_matrices[size](fluxes)
        B = B_matrices[size](fluxes)
        Y = build_Y_matrix(size, substrate_mdvs, mdv_solutions)
        X = jnp.linalg.pinv(A) @ B @ Y
        mdv_solutions.update(...)
    return mdv_solutions

# Gradient for free:
grad_obj = jax.jacfwd(lambda u: objective(forward_simulation(u, ...)))

# JIT-compiled forward sim:
fast_forward = jax.jit(forward_simulation, static_argnums=(1, 2))

# Batched Monte Carlo:
batch_forward = jax.vmap(forward_simulation, in_axes=(0, None, None, None))
```

| Pro | Con |
|---|---|
| Full performance (`jit`, `vmap`, GPU) | Major rewrite (~2,000 lines) |
| Gradients for free (`jacfwd`) | JAX's functional paradigm (no mutation, no side effects) requires rethinking the current OOP design |
| Single code path (no numpy/jax fork) | Loses SymPy symbolic inspection (can't `pprint` the matrix) |
| Pairs naturally with NumPyro for Bayesian MFA | Steeper learning curve for contributors |
| `vmap` makes Monte Carlo CIs trivial | Debugging JAX transformations is harder (tracing errors) |

**Effort:** High (2-3 weeks for a complete rewrite). But yields the cleanest, fastest,
most differentiable codebase.

#### Option C: Hybrid (SymPy for construction, JAX for execution) — RECOMMENDED

Keep SymPy for symbolic matrix construction (inspectable, educational — a key value of
`miemu`). `lambdify` to JAX functions for execution and differentiation.

```python
# Construction phase (SymPy, inspectable, educational)
symbolic_matrix = emu_map.create_emu_stoichiometry_matrix(size)
# Can pprint, inspect, teach with

# Execution phase (JAX, fast, differentiable)
lambdified = sp.lambdify(flux_symbols, symbolic_matrix, modules='jax')
A = lambdified(*flux_values)

# Gradient through the lambdified function:
A_jacobian = jax.jacfwd(lambdified)(*flux_values)
```

| Pro | Con |
|---|---|
| Keeps SymPy inspection (educational value) | Two paradigms (SymPy + JAX) |
| Gets JAX performance and auto-diff | `lambdify` overhead at construction time |
| Gradual adoption: can `jit`/`vmap` later | Some JAX operations not available via `lambdify` |
| Best of both worlds for an educational tool | Slightly more complex than pure JAX |

**Effort:** Medium (3-5 days). The existing SymPy matrix construction in
`fluxomics_data/emu.py:152` (`create_emu_stoichiometry_matrix`) already produces
symbolic matrices — just change `modules='numpy'` to `modules='jax'` in `process_matrix`
and add `jacfwd` for gradients.

#### Option D: JAX-first with NumPyro for Bayesian MFA

This is the most ambitious option and the biggest differentiator. Build the entire
pipeline in JAX from the ground up, and pair it with
[NumPyro](https://github.com/pyro-ppl/numpyro) (a probabilistic programming library built
on JAX) for Bayesian flux estimation.

```python
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

def model(flux_prior, measurements, A_fn, B_fn, substrate_mdvs):
    # Free fluxes as random variables with priors
    u = numpyro.sample("u", dist.Normal(flux_prior, 1.0))
    
    # Forward simulation (differentiable)
    sim_mdvs = forward_simulation(u, A_fn, B_fn, substrate_mdvs)
    
    # Likelihood: measured MIDs ~ Normal(simulated, sigma)
    numpyro.sample("obs", dist.Normal(sim_mdvs, measurements["sd"]), 
                   obs=measurements["mean"])

# Run HMC/NUTS sampler
kernel = numpyro.infer.NUTS(model)
mcmc = numpyro.infer.MCMC(kernel, num_warmup=500, num_samples=1000)
mcmc.run(jax.random.PRNGKey(0), ...)
# => posterior distribution over fluxes (not just point estimates + CIs)
```

| Pro | Con |
|---|---|
| **Novel**: no existing MFA tool does Bayesian flux estimation | Most ambitious option |
| Posterior distributions, not just point estimates + CIs | NumPyro adds a dependency |
| Uncertainty quantification is principled (full posteriors) | Requires JAX expertise |
| Naturally handles non-Gaussian posteriors, priors, constraints | More compute per estimate (MCMC) |
| Pairs with `arviz` (already in `pyproject.toml`) for diagnostics | Still need the full forward sim pipeline first |
| FreeFlux has **nothing** like this — true differentiator | — |

**Effort:** High (4-6 weeks, including the forward sim rewrite). But this is the path
that makes `miemu` uniquely valuable rather than "FreeFlux but smaller."

### 8.4 Recommendation

**Short term (Phase 1-3 of the roadmap):** Option C (Hybrid). Keep SymPy for
construction, add `modules='jax'` to `lambdify` calls, use `jacfwd` for gradients when
the inverse fitter is implemented. This is a 1-line change to `process_matrix`
(`forward_simulation.py:126`) plus ~50 lines for the gradient path. Minimal disruption,
immediate gradient benefit.

**Medium term (after SS fitting works):** Add `jax.jit` to the forward simulation
function. The cascade loop (`forward_simulation.py:24-46`) needs to be refactored into a
pure function (no mutation of `emu_tracer_mid` in-place — return a new dict each
iteration). This is the bug fix anyway, so it aligns naturally.

**Long term (the differentiator):** Option D. Once the forward sim and SS fitting work
end-to-end, add NumPyro as an optional backend for Bayesian flux estimation. The
`cmdstanpy`/`arviz` deps in `pyproject.toml` suggest this was always the intent. JAX +
NumPyro is a more modern, more differentiable, and more composable stack than
`cmdstanpy` (Stan). Consider replacing `cmdstanpy` with `numpyro` in the dependencies.

**What NOT to do:** Option A (FreeFlux's approach). It's the path of least resistance
but yields the least value — you'd be replicating FreeFlux's optional-JAX pattern without
getting the bigger benefits (`jit`, `vmap`, GPU, NumPyro). If you're going to adopt JAX,
commit to at least Option C.

### 8.5 Concrete changes for Option C (Hybrid)

The following changes would bring JAX into the existing codebase with minimal disruption:

1. **Add JAX as an optional dependency** in `pyproject.toml`:
   ```toml
   [project.optional-dependencies]
   jax = ["jax[cpu]"]
   ```

2. **Change `process_matrix`** (`forward_simulation.py:126`) to use `modules='jax'`:
   ```python
   # Before:
   process_element = lambda x: float(x.subs(fluxes)) if isinstance(x, sp.Expr) else 0
   # After (when JAX available):
   lambdified = sp.lambdify(list(fluxes.keys()), matrix_df, modules='jax')
   return lambdified(*fluxes.values())
   ```

3. **Refactor `forward_simulation`** (`forward_simulation.py:22`) into a pure function
   that returns all solutions (not just the last), so it's JAX-traceable:
   ```python
   def forward_simulation(model, emumap, tracer_experiment_id) -> dict:
       solutions = {}
       for size in sorted(emumap.emu_map.keys()):
           # ... build A, B, Y ...
           X = solve_matrix(A, B, Y)
           solutions[size] = X  # store, don't overwrite
       return solutions
   ```

4. **Add gradient computation** (when inverse fitting is implemented):
   ```python
   def objective(free_fluxes, ...):
       total_fluxes = null_space @ free_fluxes
       sim_mdvs = forward_simulation(total_fluxes, ...)
       return weighted_ssr(sim_mdvs, measured_mdvs)
   
   grad_objective = jax.jacfwd(objective)
   ```

5. **Add `jax.jit`** to `forward_simulation` and `objective` once they're pure:
   ```python
   fast_forward = jax.jit(forward_simulation, static_argnums=(1, 2, 3))
   fast_objective = jax.jit(objective, static_argnums=(1, 2, 3))
   fast_grad = jax.jit(jax.jacfwd(objective), static_argnums=(1, 2, 3))
   ```

### 8.6 JAX vs. the current SymPy approach: trade-offs

| Criterion | SymPy (current) | JAX (Option C/D) |
|---|---|---|
| Matrix inspection (`pprint`) | ✓ Can inspect symbolic form | ✗ Only numerical values |
| Educational transparency | ✓ Can see the symbolic A/B matrix | Partial (SymPy construction retained in Option C) |
| Forward simulation speed | Slow (Python-level substitution) | 10-100× faster (JIT-compiled XLA) |
| Gradient computation | Manual (~200 lines of chain rule) | Automatic (`jacfwd`, 1 line) |
| Monte Carlo CI speed | Sequential or `multiprocessing.Pool` | `vmap` (vectorized, GPU-optional) |
| Bayesian inference | Not supported | Native via NumPyro |
| GPU support | ✗ | ✓ |
| Debugging | Standard Python | Harder (tracing, recompilation) |
| Dependency footprint | `sympy` only | `jax[cpu]` (+ `numpyro` for Option D) |
| Maturity for MFA | FreeFlux uses this approach | No existing JAX-based MFA tool (opportunity) |

### 8.7 Summary

| Question | Answer |
|---|---|
| Should `miemu` use JAX? | **Yes, via Option C (Hybrid)** — keep SymPy for construction, JAX for execution and gradients. |
| When? | Phase 3 of the roadmap (when inverse fitting is implemented), because that's when gradients are needed. |
| Full rewrite? | Not necessary. The hybrid approach gets 80% of the benefit with 20% of the effort. |
| NumPyro for Bayesian MFA? | **Yes, long-term.** This is the biggest differentiator vs. FreeFlux. The `cmdstanpy`/`arviz` deps suggest this was always the intent — JAX+NumPyro is a more modern and more differentiable stack than Stan. |
| Risk? | Moderate. JAX's functional paradigm requires the forward simulation to be refactored into a pure function — but that's the bug fix anyway (the cascade mutation is the current bug). |

### 8.8 Empirical results (the port was done — this is what actually happened)

Sections 8.1–8.7 were written before anyone tried it. The port has since landed
(`miemu/forward_simulation.py` now runs on `jax.numpy`), so the speculation above can be
replaced with findings.

**Option C was the right call, and `lambdify(modules='jax')` works.** sympy 1.14 ships a
`JaxPrinter`. The lambdified A and B matrices trace cleanly under `jit`, `grad`, `vmap`,
and `jit ∘ vmap ∘ grad`, in float64. No fallback was needed.

**§8.5's "1-line change to `process_matrix`" was wrong, and instructively so.** The real
blocker was never the *module* argument to `lambdify` — it was that `process_matrix` did
`float(x.subs(fluxes))`, and `float()` on a JAX tracer raises. Worse, it *runs fine* with
concrete floats, so a naive `np` → `jnp` swap looks like it works and only fails when you
try to `jit` it. The fix is structural, not a one-liner: fluxes had to stop entering the
model through SymPy substitution at all.

**The port's organising idea: split static structure from the traced kernel.**

| Layer | Depends on flux values? | Implementation |
|---|---|---|
| EMU decomposition, SymPy A/B construction, the A/B split, substrate MIDs, every array shape | No | pandas + SymPy, run **once** in `build_simulator`. Never traced, and never needs to be. |
| `A(v)`, `B(v)`, the `Y` cascade, the convolutions, the linear solve | Yes | pure `jax.numpy`, inside `Simulator.simulate` |

This preserves exactly what §8.6 worried about losing: the symbolic matrices are still
built by SymPy and are still `pprint`-able. Only the *execution* moved to JAX.

**Other findings:**

- **The in-place MID mutations (`mid_vector[0] += ratio`) were a red herring.** They are in
  `calculate_tracer_mid`, which depends on tracer ratios and purity — never on fluxes. It
  belongs in the static layer. (It was still converted to `.at[].add()`, so promoting
  tracer purity to a differentiable parameter later is now a small change.)
- **`np.linalg.inv` → `jnp.linalg.solve`.** The old `try/except` around `inv` is dead code
  under JAX: a singular A yields `nan`/`inf` rather than raising, and a traced function
  cannot branch on its own values. This is a genuine, unrecoverable loss of the old error
  message; `forward_simulation` callers should check `jnp.isfinite`.
- **float64 is mandatory and process-global.** The suite asserts MIDs to `atol=1e-10`;
  float32 cannot reach that across the size cascade. `miemu/_jax.py` sets
  `jax_enable_x64`, which affects any other JAX code in the same interpreter.
- **MIDs are homogeneous of degree zero in the fluxes** — `A` and `B` are both linear and
  homogeneous, so `A(cv)⁻¹B(cv) = A(v)⁻¹B(v)`. Scaling every flux changes nothing. By
  Euler's theorem this gives `v · ∇f = 0` for any scalar function of the MIDs, which the
  test suite uses as a closed-form gradient check. It also means a *uniform* flux
  perturbation is useless for testing gradients — a trap worth knowing about.
- **Do not sell this as a speedup.** §8.2's "10-100× speedup" does not apply at this scale:
  the largest matrix in the TCA model is 14×14, where eager JAX is *slower* than numpy
  (dispatch overhead) and `jit` adds a compile. The win is a **capability** change —
  `grad` for the inverse fitter, `vmap` for Monte Carlo and HMC — not latency.

**What is still not JAX-compatible, by design:** `decompose_network`,
`create_emu_stoichiometry_matrix`, and `process_and_split_matrix` remain pandas + SymPy and
can never be traced. That is correct — they depend only on the network topology, so they
belong outside the trace, and keeping them symbolic is what preserves the inspectability
§8.6 rates as the project's differentiator.

Evidence: `tests/test_integration/test_jax_compatibility.py`.

---

## 9. Appendix: Quick File Reference

### `miemu` package

| File | Purpose | Key symbols |
|---|---|---|
| `miemu/emu_algorithm.py` | EMU decomposition (BFS) | `decompose_network:22`, `_find_participated_reactions:88`, `_atom_mapping_to_reaction:118`, `_find_matchable_atoms:219` |
| `miemu/forward_simulation.py` | Forward sim: fluxes → MIDs | `forward_simulation:22`, `process_and_split_matrix:49`, `map_reaction_rates:94`, `process_matrix:126`, `solve_matrix:154`, `create_mid_matrix:163`, `calculate_tracer_mid:230` |
| `miemu/inverse_fitting.py` | Inverse fitting (EMPTY) | — |
| `miemu/emu.py` | Dead stub (DELETE) | — |
| `miemu/data_preparation.py` | Input parsing | `parse_tracer_table:28`, `parse_flux_measurements:80`, `parse_mid_measurements:110`, `parse_reaction_equation:153`, `parse_reaction_table:237`, `load_dataset_from_csv:287`, `export_fluxomics_dataset_to_json:330`, `import_fluxomics_dataset_from_json:346` |
| `miemu/fluxomics_data/compound.py` | Compound model | `Compound:16` |
| `miemu/fluxomics_data/reaction.py` | Reaction + AtomPattern | `Reaction:20`, `AtomPattern:105` |
| `miemu/fluxomics_data/reaction_network.py` | ReactionNetwork | `ReactionNetwork:21`, `reaction_adjacency_matrix:115` |
| `miemu/fluxomics_data/emu.py` | EMU models (working) | `EMU:10`, `EMUReaction:69`, `EMUMap:133` |
| `miemu/fluxomics_data/emu_map.py` | EMU models (OLD, DELETE) | — |
| `miemu/fluxomics_data/flux_measurement.py` | Flux measurement | `FluxMeasurement:8` |
| `miemu/fluxomics_data/mid_measurement.py` | MS MID measurement | `MIDMeasurement:68`, `MIDMeasurementComponent:15` |
| `miemu/fluxomics_data/tracer.py` | Tracer models | `Tracer:16`, `TracerExperiment:75` |
| `miemu/fluxomics_data/fluxomics_dataset.py` | Dataset container | `FluxomicsDataset:14` |

### FreeFlux reference points

| Component | File:line |
|---|---|
| BFS decomposition | `freeflux/src/freeflux/core/model.py:593` |
| Linear EMU lumping | `freeflux/src/freeflux/core/model.py:765` |
| Equivalent-EMU combining | `freeflux/src/freeflux/core/model.py:816` |
| A/B matrix lambdify | `freeflux/src/freeflux/utils/utils.py:473` |
| A/B derivatives | `freeflux/src/freeflux/utils/utils.py:299,355` |
| Steady-state MDV solve | `freeflux/src/freeflux/utils/utils.py:615` |
| INST MDV solve (ODE) | `freeflux/src/freeflux/utils/utils.py:715` |
| Null space / transform | `freeflux/src/freeflux/utils/utils.py:61,67` |
| Substrate MDV | `freeflux/src/freeflux/core/mdv.py:341` |
| Natural MDV | `freeflux/src/freeflux/core/mdv.py:310` |
| Natural abundance correction | `freeflux/src/freeflux/core/mdv.py:219` |
| MDV convolution | `freeflux/src/freeflux/core/mdv.py:120,447` |
| Differentiated convolution | `freeflux/src/freeflux/core/mdv.py:470` |
| Objective function | `freeflux/src/freeflux/solver/nlpsolver.py:97` |
| Gradient | `freeflux/src/freeflux/solver/nlpsolver.py:123` |
| Hessian (Gauss-Newton) | `freeflux/src/freeflux/solver/nlpsolver.py:150` |
| SLSQP solver | `freeflux/src/freeflux/solver/nlpsolver.py:222` |
| Stoichiometric constraints | `freeflux/src/freeflux/solver/nlpsolver.py:176` |
| Local CIs | `freeflux/src/freeflux/analysis/stats.py:217` |
| Monte Carlo CIs | `freeflux/src/freeflux/analysis/fit.py:645` |
| Chi² test | `freeflux/src/freeflux/analysis/stats.py:17` |
| SS Simulator | `freeflux/src/freeflux/analysis/simulate.py:18` |
| SS Fitter | `freeflux/src/freeflux/analysis/fit.py:22` |
| INST Simulator | `freeflux/src/freeflux/analysis/inst_simulate.py:15` |
| INST Fitter | `freeflux/src/freeflux/analysis/inst_fit.py:21` |

### Test case sources

| Case | File |
|---|---|
| MDV math (Case 1) | `freeflux/docs/source/mdv.ipynb` |
| SS simulation (Case 2) | `freeflux/docs/source/ss_simulating.ipynb` |
| SS fitting (Case 3) | `freeflux/docs/source/ss_fitting.ipynb` |
| Toy model fixture (Case 4) | `freeflux/models/toy/` |
| E. coli synthetic (Case 5) | `freeflux/models/ecoli/synthetic_data/` |
