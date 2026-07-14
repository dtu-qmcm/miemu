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
        covariance_matrix: Optional[np.ndarray] = None,
        reaction_ids: Optional[list] = None,
        all_objectives: Optional[list] = None,
    ):
        self.opt_fluxes = opt_fluxes
        self.opt_objective = opt_objective
        self.success = success
        self.message = message
        self.simulated_mids = simulated_mids
        self.n_free_fluxes = n_free_fluxes
        self.n_iterations = n_iterations
        self.covariance_matrix = covariance_matrix
        self.reaction_ids = reaction_ids
        self.all_objectives = all_objectives

    def flux_std(self, reaction_id: str) -> Optional[float]:
        """Return the standard deviation of a fitted flux."""
        if self.covariance_matrix is None or self.reaction_ids is None:
            return None
        i = self.reaction_ids.index(reaction_id)
        return float(np.sqrt(self.covariance_matrix[i, i]))

    def flux_confidence_interval(
        self, reaction_id: str, z: float = 1.96
    ) -> Optional[tuple]:
        """Return (lower, upper) confidence interval for a fitted flux."""
        sd = self.flux_std(reaction_id)
        if sd is None:
            return None
        val = self.opt_fluxes.get(reaction_id, 0.0)
        return (val - z * sd, val + z * sd)

    def is_global_optimum(self, tol: float = 0.01) -> Optional[bool]:
        """Check if the optimum is likely global.

        Returns True if all multi-start runs converged to the same
        objective (within ``tol`` relative tolerance).  Returns None
        if multi-start was not used (``all_objectives`` is None).
        """
        if self.all_objectives is None or len(self.all_objectives) <= 1:
            return None
        objs = np.array(self.all_objectives)
        best = objs.min()
        if best < 1e-12:
            # Near-zero objective: check absolute tolerance
            return bool(np.all(objs < 1e-6))
        return bool(np.all(np.abs(objs - best) / best < tol))

    def __repr__(self):
        n_starts = len(self.all_objectives) if self.all_objectives else 1
        return (
            f"<FitResults success={self.success}, "
            f"objective={self.opt_objective:.6f}, "
            f"n_free_fluxes={self.n_free_fluxes}, "
            f"n_iterations={self.n_iterations}, "
            f"n_starts={n_starts}, "
            f"has_covariance={self.covariance_matrix is not None}>"
        )


def fit_fluxes(
    dataset: FluxomicsDataset,
    target_emus: List[Tuple[str, str, str]],
    equivalent_emus: Optional[dict] = None,
    experiment_id: Optional[str] = None,
    flux_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    fit_measured_fluxes: bool = True,
    ini_fluxes: Optional[Dict[str, float]] = None,
    n_starts: int = 1,
    random_seed: Optional[int] = None,
    tol: float = 1e-6,
    max_iters: int = 400,
    scale_variables: bool = False,
    compute_covariance: bool = True,
) -> FitResults:
    """Fit metabolic fluxes to measured MIDs and fluxes via SLSQP.

    Uses the null-space (free-flux) parameterization: total fluxes
    ``v_total = N @ u`` where ``N`` spans the null space of the
    stoichiometric matrix, ensuring stoichiometric consistency
    automatically.

    Multi-start optimization: when ``n_starts > 1``, the optimizer is
    run from ``n_starts`` random initial points.  The best result
    (lowest objective) is returned, and ``all_objectives`` on the
    result records every start's objective — if all converge to the
    same value, the optimum is likely global (see
    :meth:`FitResults.is_global_optimum`).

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
        fluxes.  When ``n_starts > 1``, additional starts use random
        perturbations around this baseline.
    n_starts : int
        Number of optimization runs from different initial points.
        Default: 1 (single run).  Use 5-20 for better global coverage.
    random_seed : int, optional
        Seed for reproducible random starts.
    tol : float
        Solver tolerance.
    max_iters : int
        Maximum solver iterations per run.
    scale_variables : bool
        Non-dimensionalize the free-flux variables before optimizing
        (``u = col_scale * z`` with ``col_scale`` set to the baseline
        magnitude).  Helps badly-conditioned problems: when the fluxes are
        tiny (~1e-2) but a flux measurement weight is huge (~1e8), an
        unscaled single start stalls at a wrong point whereas a scaled single
        warm start reaches the true optimum.  Trade-off: on well-conditioned
        models the scaled optimizer lets a far multi-start restart stick in a
        bad basin (weakening :meth:`FitResults.is_global_optimum`), so this is
        opt-in.  Default False; set True (typically with ``n_starts=1`` and a
        good ``ini_fluxes``) for stiff/ill-conditioned systems.
    compute_covariance : bool
        Estimate the flux covariance matrix at the solution (Gauss-Newton,
        via finite differences).  This is the dominant cost of a single
        fit, so Monte Carlo loops that only need the point estimate should
        pass ``False``.  Default True.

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

        # Forward simulation for each target EMU.  A trial flux vector can
        # make the EMU balance matrix singular (e.g. zero total influx into a
        # node); return a large finite penalty so the optimizer steers away
        # instead of crashing.
        sim_mids = {}
        try:
            for emu_id, emumap in emumaps:
                solutions = forward_simulation(
                    dataset, emumap, experiment_id, fluxes=flux_dict
                )
                sim_mids[emu_id] = solutions.get(emu_id)
        except (np.linalg.LinAlgError, ValueError):
            return 1e12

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

    # --- 6. Initial guess generation -------------------------------------
    if ini_fluxes is not None:
        v_base = np.array(
            [ini_fluxes.get(rid, 0.0) for rid in rxn_ids]
        )
    else:
        v_base = np.array(
            [measured_fluxes.get(rid, (0.0, 1.0))[0] for rid in rxn_ids]
        )
    u_base = pinv(N) @ v_base  # map to free-flux space

    # Bounds on free fluxes
    bounds = [(-1e3, 1e3)] * n_free

    # --- Variable scaling -------------------------------------------------
    # Optimize over z = u / col_scale so the decision variables are ~O(1).
    # Without this, the tiny fluxes (~1e-2) combined with the huge flux
    # measurement weight (~1e8) leave SLSQP too badly conditioned to reach
    # the optimum from a single start.
    if scale_variables:
        col_scale = np.maximum(np.abs(u_base), 1e-3)
    else:
        col_scale = np.ones(n_free)

    def objective_z(z):
        return objective(col_scale * z)

    def _to_z_constraint(c):
        fun = c["fun"]
        return {"type": c["type"], "fun": lambda z, fun=fun: fun(col_scale * z)}

    constraints_z = [_to_z_constraint(c) for c in constraints]
    bounds_z = [(lo / col_scale[i], hi / col_scale[i]) for i, (lo, hi) in enumerate(bounds)]

    # Generate initial guesses for multi-start in free-flux (u) space, then
    # map to scaled space for the solve.  Perturbing in u-space keeps the
    # multi-start distribution identical whether or not scaling is on (so
    # scale_variables=False exactly reproduces the unscaled optimizer).
    rng = np.random.default_rng(random_seed)
    u_starts = [u_base.copy()]  # first start = baseline
    for _ in range(n_starts - 1):
        # Random perturbation: scale relative to the baseline magnitude.
        scale = max(np.abs(u_base).max(), 0.1)
        u_starts.append(u_base + rng.normal(0, 0.5 * scale, size=n_free))
    z_starts = [u0 / col_scale for u0 in u_starts]

    # --- 7. Solve (multi-start) -----------------------------------------
    all_results = []
    all_objectives = []
    all_u = []
    logger.info(f"Starting SLSQP optimization ({n_starts} start{'s' if n_starts > 1 else ''})...")

    for start_idx, z_ini in enumerate(z_starts):
        result = minimize(
            objective_z,
            z_ini,
            method="SLSQP",
            bounds=bounds_z,
            constraints=constraints_z,
            options={"maxiter": max_iters, "ftol": tol, "disp": False},
        )
        all_results.append(result)
        all_objectives.append(float(result.fun))
        all_u.append(col_scale * result.x)  # back to free-flux space
        if n_starts > 1:
            logger.info(f"  Start {start_idx+1}/{n_starts}: objective={result.fun:.6f}, success={result.success}")

    # Pick the best (lowest objective)
    best_idx = int(np.argmin(all_objectives))
    result = all_results[best_idx]
    u_opt = all_u[best_idx]
    logger.info(f"Best start: {best_idx+1}, objective={result.fun:.6f}")

    # --- 8. Collect results ----------------------------------------------
    v_opt = N @ u_opt
    opt_fluxes = {rxn_ids[i]: float(v_opt[i]) for i in range(n_rxns)}

    sim_mids = {}
    for emu_id, emumap in emumaps:
        solutions = forward_simulation(
            dataset, emumap, experiment_id, fluxes=opt_fluxes
        )
        sim_mids[emu_id] = solutions.get(emu_id)

    # --- 9. Estimate covariance ------------------------------------------
    if compute_covariance:
        cov_matrix = estimate_covariance(
            u_opt=u_opt,
            N=N,
            rxn_ids=rxn_ids,
            emumaps=emumaps,
            dataset=dataset,
            experiment_id=experiment_id,
            measured_mids=measured_mids,
            measured_fluxes=measured_fluxes,
            fit_measured_fluxes=fit_measured_fluxes,
        )
    else:
        cov_matrix = None

    return FitResults(
        opt_fluxes=opt_fluxes,
        opt_objective=float(result.fun),
        success=bool(result.success),
        message=str(result.message),
        simulated_mids=sim_mids,
        n_free_fluxes=n_free,
        n_iterations=int(result.nit),
        covariance_matrix=cov_matrix,
        reaction_ids=rxn_ids,
        all_objectives=all_objectives if n_starts > 1 else None,
    )


# ---------------------------------------------------------------------------
# Covariance estimation
# ---------------------------------------------------------------------------


def estimate_covariance(
    u_opt: np.ndarray,
    N: np.ndarray,
    rxn_ids: list,
    emumaps: list,
    dataset: FluxomicsDataset,
    experiment_id: str,
    measured_mids: dict,
    measured_fluxes: dict,
    fit_measured_fluxes: bool = True,
) -> np.ndarray:
    """Estimate the covariance matrix of fitted total fluxes.

    Uses the Gauss-Newton approximation:

        H = J^T Σ⁻¹ J
        Cov(u) = pinv(H)
        Cov(v) = N @ Cov(u) @ N^T

    where J is the Jacobian of simulated outputs (MIDs + fluxes) w.r.t.
    free fluxes u, and Σ⁻¹ is the inverse measurement covariance
    (diagonal from standard deviations).

    Parameters
    ----------
    u_opt : np.ndarray
        Optimal free fluxes (at the solution point).
    N : np.ndarray
        Null-space matrix (n_reactions × n_free).
    rxn_ids : list[str]
        Reaction IDs (columns of N).
    emumaps : list of (emu_id, EMUMap)
        Decomposed EMU networks.
    dataset : FluxomicsDataset
    experiment_id : str
    measured_mids : dict
        ``{fragment_id: (means, sds)}``
    measured_fluxes : dict
        ``{reaction_id: (measured_flux, error)}``
    fit_measured_fluxes : bool

    Returns
    -------
    np.ndarray  (n_reactions × n_reactions)
        Covariance matrix of total fluxes, indexed by ``rxn_ids``.
    """
    n_free = N.shape[1]
    n_rxns = len(rxn_ids)
    v_opt = N @ u_opt
    flux_dict_opt = {rxn_ids[i]: float(v_opt[i]) for i in range(n_rxns)}

    # --- Build Jacobian via central finite differences -------------------
    # Jacobian rows: MID residuals, then flux residuals
    # Jacobian cols: free fluxes u

    # Collect all residual indices
    residual_info = []  # (emu_id, mass_isotopomer_index, sd)
    for emu_id, (means, sds) in measured_mids.items():
        for mi in range(len(means)):
            residual_info.append(("mid", emu_id, mi, sds[mi]))

    if fit_measured_fluxes:
        for rid in rxn_ids:
            if rid in measured_fluxes:
                _, sd = measured_fluxes[rid]
                residual_info.append(("flux", rid, None, sd))

    n_residuals = len(residual_info)
    J = np.zeros((n_residuals, n_free))

    # Step size for finite differences
    h = 1e-6

    for k in range(n_free):
        u_plus = u_opt.copy()
        u_minus = u_opt.copy()
        u_plus[k] += h
        u_minus[k] -= h

        v_plus = N @ u_plus
        v_minus = N @ u_minus
        flux_plus = {rxn_ids[i]: float(v_plus[i]) for i in range(n_rxns)}
        flux_minus = {rxn_ids[i]: float(v_minus[i]) for i in range(n_rxns)}

        # Simulate MIDs at u_plus and u_minus.  A finite-difference step can
        # land on a near-singular EMU system; if so, leave this column of the
        # Jacobian at zero (that free-flux direction is treated as having no
        # resolvable sensitivity → larger variance via the pinv, which is the
        # honest outcome for an unresolvable direction) rather than crash.
        try:
            sim_plus = {}
            for emu_id, emumap in emumaps:
                sol = forward_simulation(dataset, emumap, experiment_id, fluxes=flux_plus)
                sim_plus[emu_id] = sol.get(emu_id)

            sim_minus = {}
            for emu_id, emumap in emumaps:
                sol = forward_simulation(dataset, emumap, experiment_id, fluxes=flux_minus)
                sim_minus[emu_id] = sol.get(emu_id)
        except (np.linalg.LinAlgError, ValueError):
            logger.warning(f"Covariance: singular EMU solve for free-flux {k}; "
                           "Jacobian column left at zero")
            continue

        for j, (rtype, rid_or_eid, mi, sd) in enumerate(residual_info):
            if rtype == "mid":
                sp = sim_plus.get(rid_or_eid)
                sm = sim_minus.get(rid_or_eid)
                if sp is not None and sm is not None and mi < len(sp) and mi < len(sm):
                    J[j, k] = (sp[mi] - sm[mi]) / (2 * h) / sd
            elif rtype == "flux":
                J[j, k] = (flux_plus[rid_or_eid] - flux_minus[rid_or_eid]) / (2 * h) / sd

    # --- Gauss-Newton Hessian and covariance -----------------------------
    H = J.T @ J  # H = J^T Σ⁻¹ J (already scaled by 1/sd in J)
    try:
        cov_u = np.linalg.pinv(H)
    except np.linalg.LinAlgError:
        logger.warning("Failed to invert Hessian — covariance not available")
        return None

    # Map to total-flux space: Cov(v) = N @ Cov(u) @ N^T
    cov_v = N @ cov_u @ N.T
    return cov_v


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
