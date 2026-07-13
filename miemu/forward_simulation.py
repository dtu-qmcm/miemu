"""Functions performing Elementary Metabolite Unit Matrix Calculations.

For the original paper see here:

    Antoniewicz, M. R., Kelleher, J. K., et al. (2007),
    Elementary Metabolite Units (EMU): A Novel Framework for Modeling Isotopic
    Distributions. doi:10.1016/j.ymben.2006.09.001

The simulation is written in ``jax.numpy`` and is fully traceable: the
function returned by :func:`build_simulator` may be passed to ``jax.jit``,
``jax.grad`` and ``jax.vmap``.

This is possible because the model splits cleanly in two:

* **Structure** — the EMU decomposition, the symbolic stoichiometry matrices,
  the A/B split, the substrate MIDs and every array shape.  None of it depends
  on a flux value, so it is computed once, in SymPy and pandas, by
  :func:`build_simulator`.  It can never be traced, and never needs to be.
* **Numerics** — ``A(v)``, ``B(v)``, the ``Y`` cascade and the linear solve.
  These depend on the fluxes, and they are pure ``jax.numpy``.

The seam between the two is SymPy's ``lambdify(..., modules="jax")``, which
turns each symbolic matrix into a JAX-traceable function of the flux vector.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
import sympy as sp

from miemu._jax import jnp
from miemu.fluxomics_data.fluxomics_dataset import FluxomicsDataset

# A term contributing to one column of the Y matrix: either a constant MID
# (a substrate, baked in at build time) or a reference to a cascaded EMU whose
# MID is only known during the traced simulation.
_ConstTerm = Tuple[str, jnp.ndarray]  # ("const", mid_vector)
_EmuTerm = Tuple[str, str]  # ("emu", emu_id)
_Term = Union[_ConstTerm, _EmuTerm]


@dataclass(frozen=True)
class _SizeBlock:
    """The static plan for solving one EMU size."""

    size: int
    build_a: Callable  # flux vector -> A matrix
    build_b: Callable  # flux vector -> B matrix
    product_emus: Tuple[str, ...]  # rows of A, in order
    y_terms: Tuple[Tuple[_Term, ...], ...]  # one entry per column of B
    y_lengths: Tuple[int, ...]  # MID length of each Y row
    y_width: int  # padded width of Y


@dataclass(frozen=True)
class Simulator:
    """A compiled-once, JAX-traceable EMU forward simulation.

    Attributes
    ----------
    flux_ids : tuple[str, ...]
        Canonical flux ordering, spanning the whole reaction network.  The
        vector passed to :attr:`simulate` must follow it.
    simulate : Callable[[jax.Array], dict[str, jax.Array]]
        Pure function from a flux vector to ``{emu_id: MID vector}``.  Safe to
        wrap in ``jax.jit``, ``jax.grad`` and ``jax.vmap``.
    required_flux_ids : frozenset[str]
        The reactions this EMU decomposition actually depends on — a subset of
        :attr:`flux_ids`.  The MIDs are constant in the rest, so their gradient
        is exactly zero.

    Examples
    --------
    >>> sim = build_simulator(model, emumap, "exp1")
    >>> mids = jax.jit(sim.simulate)(sim.flux_vector({"v1": 100.0, ...}))
    >>> jax.grad(lambda v: sim.simulate(v)["Glu_12345"][0])(flux_vector)
    """

    flux_ids: Tuple[str, ...]
    simulate: Callable
    required_flux_ids: frozenset

    def flux_vector(self, fluxes: Dict[str, float]) -> jnp.ndarray:
        """Order a ``{reaction_id: flux}`` mapping into a flux vector.

        Reactions absent from *fluxes* are set to zero, which is only allowed
        for reactions the EMU network does not use.
        """
        missing = self.required_flux_ids - fluxes.keys()
        if missing:
            raise KeyError(
                "No flux given for reaction(s) the EMU network needs: "
                f"{sorted(missing)}"
            )
        return jnp.array([float(fluxes.get(rid, 0.0)) for rid in self.flux_ids])


def build_simulator(
    model: FluxomicsDataset, emumap, tracer_experiment_id: str
) -> Simulator:
    """Build a JAX-traceable forward simulation for one tracer experiment.

    All of the symbolic and structural work happens here, once.  The returned
    :attr:`Simulator.simulate` is pure ``jax.numpy``.

    Parameters
    ----------
    model : FluxomicsDataset
        The dataset containing the reaction network and tracer experiments.
    emumap : EMUMap
        The decomposed EMU network from ``decompose_network``.
    tracer_experiment_id : str
        Key into ``model.tracer_experiments``.

    Returns
    -------
    Simulator
    """
    tracer_experiment = model.tracer_experiments[tracer_experiment_id]

    flux_ids = tuple(
        sorted(reaction.id for reaction in model.reaction_network.reactions)
    )
    flux_symbols = [sp.Symbol(rid) for rid in flux_ids]

    blocks: List[_SizeBlock] = []
    required: set = set()
    # MID length of every EMU solved so far — needed to pad the Y matrix of
    # later sizes, and known statically because an EMU of size s has s+1
    # mass isotopomers.
    solved_lengths: Dict[str, int] = {}

    for size in sorted(emumap.emu_map.keys()):
        matrix = emumap.create_emu_stoichiometry_matrix(emu_size=size)
        matrix_a, matrix_b = process_and_split_matrix(matrix)

        required |= {
            str(sym)
            for df in (matrix_a, matrix_b)
            for expr in df.to_numpy().ravel()
            if isinstance(expr, sp.Expr)
            for sym in expr.free_symbols
        }

        build_a = _lambdify_matrix(matrix_a, flux_symbols)
        build_b = _lambdify_matrix(matrix_b, flux_symbols)

        # Source EMUs (columns of B) — substrates and previously solved EMUs.
        y_terms = tuple(
            _plan_mid_terms(emu, tracer_experiment, solved_lengths)
            for emu in matrix_b.columns
        )
        y_lengths = tuple(_terms_length(terms) for terms in y_terms)

        product_emus = tuple(matrix_a.index)
        blocks.append(
            _SizeBlock(
                size=size,
                build_a=build_a,
                build_b=build_b,
                product_emus=product_emus,
                y_terms=y_terms,
                y_lengths=y_lengths,
                y_width=max(y_lengths),
            )
        )

        # Every EMU of size `size` has size+1 mass isotopomers.
        for emu_id in product_emus:
            solved_lengths[emu_id] = size + 1

    def simulate(fluxes: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Solve the EMU cascade for a flux vector.  Pure; JAX-traceable."""
        solved: Dict[str, jnp.ndarray] = {}
        for block in blocks:
            matrix_a = block.build_a(fluxes)
            matrix_b = block.build_b(fluxes)
            mid_matrix = _assemble_mid_matrix(
                block.y_terms, block.y_lengths, block.y_width, solved
            )
            solution = solve_matrix(matrix_a, matrix_b, mid_matrix)
            solved = {
                **solved,
                **dict(zip(block.product_emus, solution)),
            }
        return solved

    return Simulator(
        flux_ids=flux_ids,
        simulate=simulate,
        required_flux_ids=frozenset(required),
    )


def forward_simulation(
    model: FluxomicsDataset,
    emumap,
    tracer_experiment_id: str,
    fluxes: Optional[Dict[str, float]] = None,
) -> Dict[str, jnp.ndarray]:
    """Run the EMU forward simulation for a given model and tracer experiment.

    Solves the EMU steady-state mass balance A·x = B·y for each EMU size
    (ascending), cascading solved MIDs from smaller sizes into the Y matrix
    of larger sizes.

    This is a convenience wrapper: it builds a :class:`Simulator` and runs it
    once.  Callers that simulate repeatedly — an optimiser, an MCMC sampler —
    should call :func:`build_simulator` themselves and reuse (and ``jit``) the
    returned ``simulate``, so the symbolic work is not repeated.

    Parameters
    ----------
    model : FluxomicsDataset
        The dataset containing flux measurements and tracer experiments.
    emumap : EMUMap
        The decomposed EMU network from ``decompose_network``.
    tracer_experiment_id : str
        Key into ``model.tracer_experiments``.
    fluxes : dict[str, float], optional
        If provided, overrides the dataset's flux measurements.  Keys are
        reaction IDs, values are flux values.

    Returns
    -------
    dict[str, jax.Array]
        Mapping from EMU ID (e.g. ``"Glu_12345"``) to its simulated MID
        vector.
    """
    simulator = build_simulator(model, emumap, tracer_experiment_id)

    if fluxes is None:
        fluxes = map_reaction_rates(model, experiment_id=tracer_experiment_id)

    return simulator.simulate(simulator.flux_vector(fluxes))


def _lambdify_matrix(
    matrix_df: pd.DataFrame, flux_symbols: Sequence[sp.Symbol]
) -> Callable:
    """Turn a DataFrame of SymPy expressions into a JAX function of the fluxes.

    Empty cells mean "no reaction connects these EMUs" and become zeros.  The
    returned function takes the flux *vector* (ordered like *flux_symbols*) and
    returns a JAX array, so it composes with ``jit``/``grad``/``vmap``.
    """
    filled = matrix_df.where(matrix_df.notna(), 0)
    symbolic = sp.Matrix(filled.to_numpy().tolist())
    lambdified = sp.lambdify(flux_symbols, symbolic, modules="jax")
    return lambda fluxes: lambdified(*fluxes)


def _plan_mid_terms(
    emu: str,
    tracer_experiment,
    solved_lengths: Dict[str, int],
) -> Tuple[_Term, ...]:
    """Plan how to build one source EMU's MID vector.

    A source EMU is either a single EMU or a product of EMUs (``"A_1 * B_23"``)
    whose MIDs convolve.  Each part resolves to a substrate MID — constant, so
    it is computed now — or to an EMU solved earlier in the cascade, which can
    only be looked up during the traced simulation.
    """
    terms: List[_Term] = []

    for part in emu.split(" * "):
        compound, _, atom_positions = part.rpartition("_")

        if compound in tracer_experiment.get_compounds():
            positions = set(map(int, atom_positions))
            terms.append(
                (
                    "const",
                    calculate_tracer_mid(
                        compound, positions, tracer_experiment
                    ),
                )
            )
        elif part in solved_lengths:
            terms.append(("emu", part))
        else:
            # A dead-end source: no tracer, and never produced by a reaction
            # (e.g. Asp in the TCA model).  Default it to 100% unlabelled.
            # The vector is sized from *this part's* atom count, so it stays
            # correct even inside a convolved product.
            unlabelled = jnp.zeros(_emu_mid_length(part)).at[0].set(1.0)
            terms.append(("const", unlabelled))

    return tuple(terms)


def _terms_length(terms: Sequence[_Term]) -> int:
    """Length of the MID vector the *terms* convolve to."""
    lengths = [
        len(value) if kind == "const" else _emu_mid_length(value)
        for kind, value in terms
    ]
    # Convolving vectors of length n1..nk gives sum(ni) - (k - 1).
    return sum(lengths) - (len(lengths) - 1)


def _emu_mid_length(emu_id: str) -> int:
    """Return an EMU's mass-isotopomer count, read off its atom positions."""
    return len(emu_id.rpartition("_")[2]) + 1


def _assemble_mid_matrix(
    y_terms: Sequence[Tuple[_Term, ...]],
    y_lengths: Sequence[int],
    y_width: int,
    solved: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """Build the Y matrix for one EMU size.  Traced; shapes are static."""
    rows = []

    for terms, length in zip(y_terms, y_lengths):
        vectors = [
            value if kind == "const" else solved[value] for kind, value in terms
        ]
        mid = vectors[0]
        for vector in vectors[1:]:
            mid = jnp.convolve(mid, vector)
        rows.append(jnp.pad(mid, (0, y_width - length)))

    return jnp.stack(rows)


def process_and_split_matrix(matrix):
    """
    Return A and B matrices according to the EMU algorithm.

    Parameters
    ----------
    matrix : pd.DataFrame
        The matrix to be processed and split, typically representing stoichiometries or interactions within an EMU network.

    Returns
    -------
    tuple of pd.DataFrame
        A tuple containing two pandas DataFrames after splitting and processing the input matrix. The first matrix's diagonal is adjusted to include non-NaN values from corresponding rows.
    """
    # Remove columns with all NaN values
    cleaned_matrix = matrix.dropna(axis=1, how="all")

    # Identify the row indices to split the matrix
    split_indices = [
        idx for idx in matrix.index if idx not in cleaned_matrix.columns
    ]

    # Split the matrix into two based on the identified indices
    matrix_A = (cleaned_matrix.loc[~cleaned_matrix.index.isin(split_indices)]).T
    matrix_B = (cleaned_matrix.loc[cleaned_matrix.index.isin(split_indices)]).T

    # Adjust the diagonal of the first matrix
    for i in range(len(matrix_A)):
        non_nan_values = (
            matrix_A.iloc[i].dropna().tolist()
            + matrix_B.iloc[i].dropna().tolist()
        )
        updated_values = 0
        for item in non_nan_values:
            # Copy the list to avoid modifying the original matrices
            updated_values += -1 * item.copy()

        # Assign the updated list to the diagonal element
        matrix_A.iat[i, i] = updated_values

    matrix_B = matrix_B.map(lambda x: -x if not pd.isnull(x) else x)

    return matrix_A, matrix_B


def map_reaction_rates(
    dataset: FluxomicsDataset, experiment_id: Optional[str] = None
) -> Dict[str, float]:
    """
    Map reaction rates from flux measurements, ensuring all reactions are valid within the network.

    Parameters
    ----------
    dataset : FluxomicsDataset
        The dataset containing flux measurements and a reaction network.
    experiment_id : str, optional
        If provided, only flux measurements matching this experiment ID are
        used.  Otherwise all measurements are used (last wins).

    Returns
    -------
    dict[str, float]
        A dictionary where keys are reaction IDs and values are the measured fluxes.
    """
    reaction_rate_dict = {}
    network_reactions = {
        reaction.id for reaction in dataset.reaction_network.reactions
    }

    for measurement in dataset.flux_measurements:
        if (
            experiment_id is not None
            and measurement.experiment_id != experiment_id
        ):
            continue

        if measurement.reaction_id not in network_reactions:
            import logging

            logging.warning(
                f"Reaction {measurement.reaction_id} is not in the reaction network."
            )
        else:
            reaction_rate_dict[measurement.reaction_id] = (
                measurement.measured_flux
            )

    return reaction_rate_dict


def solve_matrix(matrix_A, matrix_B, Y):
    """Return the MID of each emu given the A and B matrices.

    Solves ``A·X = B·Y`` directly rather than forming ``inv(A)``, which is both
    more accurate and cheaper.

    Note that a singular A does not raise here — JAX returns ``nan``/``inf``
    instead, because a traced function cannot branch on its own values.  Callers
    that need a loud failure should check the result with ``jnp.isfinite``.
    """
    return jnp.linalg.solve(matrix_A, matrix_B @ Y)


def create_mid_matrix(
    emu_size: int,
    emu_list: List[str],
    tracer_experiment,
    emu_mid: Dict[str, jnp.ndarray],
) -> jnp.ndarray:
    """
    Generate a MID matrix for a list of EMUs based on tracer information.

    The simulation itself does not call this — :func:`build_simulator` plans the
    Y matrix once and assembles it inside the traced kernel.  It is kept because
    it is a useful thing to call by hand when working through the algorithm.

    Parameters
    ----------
    emu_size : int
        Ignored; kept so the signature does not change.  Each MID's length is
        now read from its own EMU ID, which is also correct for a part of a
        convolved product (where ``emu_size`` was the *outer* size, and wrong).
    emu_list : List[str]
        List of source EMU IDs (columns of the B matrix).
    tracer_experiment : TracerExperiment
        A TracerExperiment object containing tracer information.
    emu_mid : Dict[str, jax.Array]
        Dictionary of previously solved MIDs (the cascade).  Keys are EMU IDs.

    Returns
    -------
    jax.Array
        MID matrix where each row corresponds to a source EMU.
    """
    del emu_size
    solved_lengths = {emu_id: len(mid) for emu_id, mid in emu_mid.items()}
    terms = tuple(
        _plan_mid_terms(emu, tracer_experiment, solved_lengths)
        for emu in emu_list
    )
    lengths = tuple(_terms_length(t) for t in terms)
    return _assemble_mid_matrix(terms, lengths, max(lengths), emu_mid)


def calculate_tracer_mid(compound, positions, tracer_experiment) -> jnp.ndarray:
    """
    Calculate the MID vector for a specific EMU based on a list of tracers.

    For each tracer matching the compound, count how many of the EMU's
    atom positions are labeled by that tracer.  The MID contribution is a
    delta at the corresponding mass-isotopomer, scaled by the tracer ratio
    and purity.  The remaining (unlabeled) fraction of the substrate
    contributes to M+0.

    Parameters
    ----------
    compound : str
        The compound name of the EMU.
    positions : set[int]
        Set of atom positions in the EMU (1-indexed).
    tracer_experiment : TracerExperiment
        A TracerExperiment object containing tracer information.

    Returns
    -------
    jax.Array
        The normalized MID vector for the EMU.
    """
    emu_size = len(positions)
    mid_vector = jnp.zeros(emu_size + 1)
    total_ratio = 0.0

    for tracer in tracer_experiment.tracers.values():
        if tracer.compound != compound:
            continue

        ratio = tracer_experiment.tracer_ratios.get(tracer.isotope, 0)
        total_ratio += ratio

        # How many of the EMU's atoms are labeled by this tracer?
        labeled_in_emu = len(positions & tracer.labelled_atom_positions)

        if labeled_in_emu == 0:
            # Tracer doesn't label any atoms in this EMU → contributes to M+0
            mid_vector = mid_vector.at[0].add(ratio)
        else:
            # With probability `purity`, the labeled atoms are actually labeled
            mid_vector = mid_vector.at[labeled_in_emu].add(
                ratio * tracer.purity
            )
            # With probability (1 - purity), they are unlabeled
            mid_vector = mid_vector.at[0].add(ratio * (1 - tracer.purity))

    # Add unlabeled substrate portion (1 - total_ratio)
    unlabeled_portion = 1.0 - total_ratio
    if unlabeled_portion > 0:
        mid_vector = mid_vector.at[0].add(unlabeled_portion)

    # Normalize to sum to 1
    return mid_vector / mid_vector.sum()
