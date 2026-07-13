"""Inverse fitting of metabolic flux models to measurement data.

Implements flux estimation by minimizing the weighted sum of squared
residuals between simulated and measured MIDs (and optionally measured
fluxes), using the EMU forward simulation as the forward model and
``scipy.optimize.minimize`` (SLSQP) as the solver.

The free-flux parameterization reduces the number of decision variables
and automatically enforces stoichiometric consistency: total fluxes
``v_total`` are expressed as ``v_total = N @ u``, where ``N`` is the null
space of the stoichiometric matrix ``S`` and ``u`` are the free fluxes.

For the original EMU algorithm see:

    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling
    Isotopic Distributions. doi:10.1016/j.ymben.2006.09.001

The fitting approach follows FreeFlux (freeflux/src/freeflux/solver/
nlpsolver.py and analysis/fit.py), adapted to miemu's Pydantic data
model and SymPy-based matrix construction.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import null_space, pinv
from scipy.optimize import minimize

from miemu.emu_algorithm import decompose_network
from miemu.fluxomics_data.emu import EMU, EMUMap
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset
from miemu.forward_simulation import forward_simulation

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stoichiometric matrix
# ---------------------------------------------------------------------------


def identify_balanced_compounds(reaction_network) -> list:
    """Return compounds that participate as both reactant and product.

    These are the metabolites at steady state — they appear in the
    stoichiometric matrix.  End substrates (only reactants) and end
    products (only products) are excluded.
    """
    roles: dict[str, set] = {}
    for reaction in reaction_network.reactions:
        for compound, stoich in reaction.stoichiometry.items():
            net = sum(stoich.values())
            if compound not in roles:
                roles[compound] = set()
            if net < 0:
                roles[compound].add("reactant")
            elif net > 0:
                roles[compound].add("product")
    return sorted(
        c for c, r in roles.items() if "reactant" in r and "product" in r
    )


def build_stoichiometric_matrix(
    reaction_network,
    balanced_compounds: Optional[list] = None,
) -> Tuple[np.ndarray, list, list]:
    """Build the stoichiometric matrix S for balanced compounds.

    Parameters
    ----------
    reaction_network : ReactionNetwork
    balanced_compounds : list, optional
        Compounds at steady state.  If None, auto-detected.

    Returns
    -------
    S : np.ndarray  (n_balanced × n_reactions)
    balanced_compounds : list[str]
    reaction_ids : list[str]
    """
    if balanced_compounds is None:
        balanced_compounds = identify_balanced_compounds(reaction_network)

    reactions = sorted(reaction_network.reactions, key=lambda r: r.id)
    reaction_ids = [r.id for r in reactions]

    S = np.zeros((len(balanced_compounds), len(reactions)))
    for j, reaction in enumerate(reactions):
        for compound, stoich in reaction.stoichiometry.items():
            if compound in balanced_compounds:
                i = balanced_compounds.index(compound)
                S[i, j] += sum(stoich.values())
    return S, balanced_compounds, reaction_ids


# ---------------------------------------------------------------------------
# Inverse fitting
# ---------------------------------------------------------------------------


class FitResults:
    """Container for inverse fitting results."""

    def __init__(
        self,
        opt_fluxes: Dict[str, float],
        opt_objective: float,
        success: bool,
        message: str,
        simulated_mids: Dict[str, np.ndarray],
        n_free_fluxes: int,
        n_iterations: int,
    ):
        self.opt_fluxes = opt_fluxes
        self.opt_objective = opt_objective
        self.success = success
        self.message = message
        self.simulated_mids = simulated_mids
        self.n_free_fluxes = n_free_fluxes
        self.n_iterations = n_iterations

    def __repr__(self):
        return (
            f"<FitResults success={self.success}, "
            f"objective={self.opt_objective:.6f}, "
            f"n_free_fluxes={self.n_free_fluxes}, "
            f"n_iterations={self.n_iterations}>"
        )


def fit_fluxes(
    dataset: FluxomicsDataset,
    target_emus: List[Tuple[str, str, str]],
    equivalent_emus: Optional[dict] = None,
    experiment_id: Optional[str] = None,
    flux_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fit_measured_fluxes: bool = True,
    ini_fluxes: Optional[Dict[str, float]] = None,
    tol: float = 1e-6,
    max_iters: int = 400,
) -> FitResults:
    """Fit metabolic fluxes to measured MIDs and fluxes via SLSQP.

    Uses the null-space (free-flux) parameterization: total fluxes
    ``v_total = N @ u`` where ``N`` spans the null space of the
    stoichiometric matrix, ensuring stoichiometric consistency
    automatically.

    Parameters
    ----------
    dataset : FluxomicsDataset
        Dataset with reaction network, tracers, and measurements.
    target_emus : list of (emu_id, compound, atom_pattern)
        EMUs to decompose and simulate.  ``emu_id`` is matched against
        ``MIDMeasurement.fragment_id`` to find measured MIDs.
    equivalent_emus : dict, optional
        Equivalent EMUs for symmetric metabolites (same format as
        ``decompose_network``).
    experiment_id : str, optional
        Tracer experiment to use.  If None, uses the first one.
    flux_bounds : dict, optional
        ``{reaction_id: (lower, upper)}`` bounds on *net* fluxes.
        Default: (-100, 100) for all.
    fit_measured_fluxes : bool
        Whether to include flux measurements in the objective.
    ini_fluxes : dict, optional
        Initial guess ``{reaction_id: value}``.  If None, uses measured
        fluxes.
    tol : float
        Solver tolerance.
    max_iters : int
        Maximum solver iterations.

    Returns
    -------
    FitResults
    """
    if equivalent_emus is None:
        equivalent_emus = {}
    if experiment_id is None:
        experiment_id = list(dataset.tracer_experiments.keys())[0]
    if flux_bounds is None:
        flux_bounds = {}

    # --- 1. Stoichiometric matrix & null space ---------------------------
    S, balanced_cpd, rxn_ids = build_stoichiometric_matrix(
        dataset.reaction_network
    )
    n_rxns = len(rxn_ids)
    N = null_space(S)  # shape (n_rxns, n_free)
    n_free = N.shape[1]
    logger.info(
        f"Stoichiometric matrix: {S.shape[0]} balanced compounds × "
        f"{n_rxns} reactions. Null space dimension: {n_free}"
    )

    # --- 2. Decompose EMU network (once) ---------------------------------
    emumaps: list[tuple[str, EMUMap]] = []
    for emu_id, compound, atoms in target_emus:
        target = EMU(id=emu_id, compound=compound, atom_number_input=atoms)
        emumap = decompose_network(
            target, dataset.reaction_network, equivalent_emus=equivalent_emus
        )
        emumaps.append((emu_id, emumap))
    logger.info(f"Decomposed {len(emumaps)} target EMUs")

    # --- 3. Collect measured MIDs ----------------------------------------
    measured_mids = _collect_measured_mids(dataset, experiment_id)
    measured_fluxes = _collect_measured_fluxes(dataset, experiment_id)

    # --- 4. Build objective ----------------------------------------------
    def objective(u):
        v_total = N @ u
        flux_dict = {rxn_ids[i]: float(v_total[i]) for i in range(n_rxns)}

        # Forward simulation for each target EMU
        sim_mids = {}
        for emu_id, emumap in emumaps:
            solutions = forward_simulation(
                dataset, emumap, experiment_id, fluxes=flux_dict
            )
            sim_mids[emu_id] = solutions.get(emu_id)

        # MID residuals (weighted by inverse std)
        obj_val = 0.0
        for emu_id, (means, sds) in measured_mids.items():
            sim = sim_mids.get(emu_id)
            if sim is None:
                continue
            for mi, (m_exp, sd) in enumerate(zip(means, sds)):
                if mi < len(sim) and sd > 0:
                    obj_val += ((sim[mi] - m_exp) / sd) ** 2

        # Flux residuals
        if fit_measured_fluxes:
            for rid, (m_val, sd) in measured_fluxes.items():
                if rid in flux_dict and sd > 0:
                    obj_val += ((flux_dict[rid] - m_val) / sd) ** 2

        return obj_val

    # --- 5. Constraints: v_total >= 0 ------------------------------------
    constraints = [
        {
            "type": "ineq",
            "fun": lambda u: N @ u,  # v_total >= 0
        }
    ]

    # Net-flux bounds (optional):  lb <= v_net <= ub
    # For simplicity, apply bounds on total fluxes via additional constraints
    for rid, (lb, ub) in flux_bounds.items():
        if rid in rxn_ids:
            j = rxn_ids.index(rid)
            # N[:, j] row → but we need the j-th component of N@u
            # v_total[j] = N[j, :] @ u  >= lb  (lower bound)
            # v_total[j] <= ub  →  -N[j, :] @ u >= -ub
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda u, j=j, lb=lb: N[j] @ u - lb,
                }
            )
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda u, j=j, ub=ub: -(N[j] @ u) + ub,
                }
            )

    # --- 6. Initial guess ------------------------------------------------
    if ini_fluxes is not None:
        v_ini = np.array(
            [ini_fluxes.get(rid, 0.0) for rid in rxn_ids]
        )
    else:
        v_ini = np.array(
            [measured_fluxes.get(rid, (0.0, 1.0))[0] for rid in rxn_ids]
        )
    # Map to free-flux space: u = pinv(N) @ v
    u_ini = pinv(N) @ v_ini

    # Bounds on free fluxes: (-inf, inf) — the non-negativity of v_total
    # is enforced by constraints.  But for stability, use a wide range.
    bounds = [(-1e3, 1e3)] * n_free

    # --- 7. Solve --------------------------------------------------------
    logger.info("Starting SLSQP optimization...")
    result = minimize(
        objective,
        u_ini,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": max_iters, "ftol": tol, "disp": False},
    )

    # --- 8. Collect results ----------------------------------------------
    v_opt = N @ result.x
    opt_fluxes = {rxn_ids[i]: float(v_opt[i]) for i in range(n_rxns)}

    sim_mids = {}
    for emu_id, emumap in emumaps:
        solutions = forward_simulation(
            dataset, emumap, experiment_id, fluxes=opt_fluxes
        )
        sim_mids[emu_id] = solutions.get(emu_id)

    return FitResults(
        opt_fluxes=opt_fluxes,
        opt_objective=float(result.fun),
        success=bool(result.success),
        message=str(result.message),
        simulated_mids=sim_mids,
        n_free_fluxes=n_free,
        n_iterations=int(result.nit),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _collect_measured_mids(
    dataset: FluxomicsDataset, experiment_id: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Extract measured MID means and stds from the dataset.

    Returns
    -------
    dict
        ``{fragment_id: (means_array, sds_array)}``
    """
    out = {}
    for mid in dataset.mid_measurements:
        if mid.experiment_id != experiment_id:
            continue
        components = sorted(
            mid.measured_components,
            key=lambda c: int(c.mass_isotopomer_id),
        )
        means = np.array([c.normalized_intensity for c in components])
        sds = np.array([c.measured_std_dev for c in components])
        out[mid.fragment_id] = (means, sds)
    return out


def _collect_measured_fluxes(
    dataset: FluxomicsDataset, experiment_id: str
) -> dict[str, tuple[float, float]]:
    """Extract measured flux values and errors.

    Returns
    -------
    dict
        ``{reaction_id: (measured_flux, error)}``
    """
    out = {}
    for fm in dataset.flux_measurements:
        if fm.experiment_id != experiment_id:
            continue
        out[fm.reaction_id] = (fm.measured_flux, fm.measurement_error)
    return out
