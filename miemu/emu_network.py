"""EMU networks: the EMU decomposition as static arrays for JAX.

`decompose_network` traces each target EMU back through the reaction network
and returns the EMU reactions that produce it and its precursors. This module
gathers those reactions for several targets and arranges them by EMU size,
the way OpenFLUX's `buildEMUdnsMat` arranges its balance matrices.

Each size gets a block. A block's sources, the MIDs that feed its EMUs, are
ordered as

1. the block's own EMUs, which are simulated,
2. constant sources: input EMUs, and combinations of input EMUs only, whose
   MIDs never change,
3. convolutions, combinations of EMUs involving simulated ones.

An edge list says which source feeds which EMU through which reaction.
"""

from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np

from miemu.emu_algorithm import decompose_network
from miemu.fluxomics_data.emu import EMU, EMUReaction
from miemu.fluxomics_data.reaction_network import ReactionNetwork
from miemu.mid import convolve

# A part of a convolution: (block index, row) of a simulated EMU, or
# (INPUT, index) of an input EMU in `EMUNetwork.input_emus`.
INPUT = -1
ConvolutionPart = tuple[int, int]


def split_emu_id(emu_id: str) -> tuple[str, tuple[int, ...]]:
    """Split an EMU id like "PYR_in_123" into its compound and atoms."""
    compound, _, atoms = emu_id.rpartition("_")
    if not compound or not atoms.isdigit():
        raise ValueError(f"'{emu_id}' is not an EMU id like 'PYR_123'.")
    return compound, tuple(int(a) for a in atoms)


def emu_size(emu_id: str) -> int:
    """Get an EMU's number of atoms from its id."""
    return len(split_emu_id(emu_id)[1])


# eq=False makes these hash by identity. They sit in static fields, which JAX
# hashes and compares, and numpy array fields can do neither by value.
@dataclass(frozen=True, eq=False)
class EMUBlock:
    """The EMUs of one size and the edges that feed them.

    Attributes
    ----------
    size : int
        The number of atoms of the block's EMUs.
    emus : tuple[str, ...]
        Ids of the simulated EMUs, i.e. the rows of the block's state.
    constant_sources : np.ndarray
        MIDs of the constant sources.
    convolutions : tuple[tuple[ConvolutionPart, ...], ...]
        The parts of each convolution source.
    prod_idx : np.ndarray
        For each edge, the EMU (row) it feeds.
    src_idx : np.ndarray
        For each edge, its source, indexing the sources in the order
        described in the module docstring.
    rxn_idx : np.ndarray
        For each edge, its reaction.
    coef : np.ndarray
        For each edge, its stoichiometric coefficient.
    """

    size: int
    emus: tuple[str, ...]
    constant_sources: np.ndarray
    convolutions: tuple[tuple[ConvolutionPart, ...], ...]
    prod_idx: np.ndarray
    src_idx: np.ndarray
    rxn_idx: np.ndarray
    coef: np.ndarray


@dataclass(frozen=True, eq=False)
class EMUNetwork:
    """The simulated EMUs of a model, in blocks of increasing size.

    Attributes
    ----------
    reactions : tuple[str, ...]
        Ids of the network's reactions, in the order fluxes are given in. A
        reversible reaction appears as two irreversible ones, `id` and
        `id_rev`.
    blocks : tuple[EMUBlock, ...]
        One block per EMU size that has simulated EMUs.
    input_emus : tuple[str, ...]
        Ids of the input substrate EMUs.
    input_mids : tuple[np.ndarray, ...]
        The input EMUs' MIDs.
    """

    reactions: tuple[str, ...]
    blocks: tuple[EMUBlock, ...]
    input_emus: tuple[str, ...]
    input_mids: tuple[np.ndarray, ...]

    @property
    def emus(self) -> tuple[str, ...]:
        """Every simulated EMU, block by block."""
        return tuple(e for block in self.blocks for e in block.emus)

    def locate(self, emu_id: str) -> tuple[int, int]:
        """Find an EMU's block and row."""
        for b, block in enumerate(self.blocks):
            if emu_id in block.emus:
                return b, block.emus.index(emu_id)
        raise KeyError(f"EMU '{emu_id}' is not simulated.")


def decompose(
    network: ReactionNetwork, targets: Sequence[str]
) -> list[EMUReaction]:
    """Collect the EMU reactions miemu finds for several target EMUs.

    The result is sorted, since miemu returns sets whose order changes from
    run to run.
    """
    reactions = set()
    for target in targets:
        compound, atoms = split_emu_id(target)
        target_emu = EMU(
            id=target,
            compound=compound,
            atom_number_input="".join(map(str, atoms)),
        )
        emu_map = decompose_network(target_emu, network)
        for size_reactions in emu_map.emu_map.values():
            reactions.update(size_reactions)
    return sorted(
        reactions,
        key=lambda r: (r.reaction_id, sorted(r.emu_stoichiometry.items())),
    )


def _check_emu_reaction(emu_reaction: EMUReaction) -> None:
    """Check that an EMU reaction is one product made from whole reactants.

    Symmetric molecules and fractional stoichiometries give EMU reactions with
    fractional coefficients, which are not handled.
    """
    stoichiometry = emu_reaction.emu_stoichiometry
    products = [e for e, c in stoichiometry.items() if c > 0]
    reactants = [e for e, c in stoichiometry.items() if c < 0]
    sizes_add_up = len(products) == 1 and sum(map(emu_size, reactants)) == (
        emu_size(products[0])
    )
    unit = all(abs(c) == 1 for c in stoichiometry.values())
    if not (sizes_add_up and unit and reactants):
        msg = (
            f"EMU reaction {emu_reaction.reaction_id} {stoichiometry} is not "
            "one product made from whole reactants with unit coefficients. "
            "Symmetric molecules are not supported."
        )
        raise NotImplementedError(msg)


def build_emu_network(
    network: ReactionNetwork,
    targets: Sequence[str],
    input_mid: Callable[[str, tuple[int, ...]], np.ndarray],
    inputs: Collection[str] = (),
) -> EMUNetwork:
    """Decompose a network and arrange the result for simulation.

    Parameters
    ----------
    network : ReactionNetwork
        The reaction network.
    targets : Sequence[str]
        The EMUs to simulate, e.g. "CIT_123456". Their precursors are
        simulated too.
    input_mid : Callable[[str, tuple[int, ...]], np.ndarray]
        Gives an input EMU's MID from its compound and atoms.
    inputs : Collection[str], default: ()
        Compounds whose MIDs `input_mid` gives even though a reaction
        produces them, such as a fixed extracellular pool that exchanges with
        an intracellular one. Compounds that no reaction produces are inputs
        anyway.

    Returns
    -------
    EMUNetwork
        The simulated EMUs and the edges that feed them.
    """
    reaction_ids = tuple(sorted(r.id for r in network.reactions))
    emu_reactions = decompose(network, targets)
    for emu_reaction in emu_reactions:
        _check_emu_reaction(emu_reaction)

    produced = {
        e
        for emu_reaction in emu_reactions
        for e, c in emu_reaction.emu_stoichiometry.items()
        if c > 0
    }
    all_emus = set(targets)
    for emu_reaction in emu_reactions:
        all_emus.update(emu_reaction.emu_stoichiometry)
    simulated, input_emus = [], []
    for emu in sorted(all_emus, key=lambda e: (emu_size(e), e)):
        is_input = emu not in produced or split_emu_id(emu)[0] in inputs
        (input_emus if is_input else simulated).append(emu)
    unsimulated_targets = set(targets) - set(simulated)
    if unsimulated_targets:
        msg = f"No reaction produces target EMUs {unsimulated_targets}."
        raise ValueError(msg)
    input_mids = tuple(
        np.asarray(input_mid(*split_emu_id(e)), dtype=float) for e in input_emus
    )

    sizes = sorted({emu_size(e) for e in simulated})
    block_emus = {k: [e for e in simulated if emu_size(e) == k] for k in sizes}
    location = {
        e: (b, row)
        for b, k in enumerate(sizes)
        for row, e in enumerate(block_emus[k])
    }

    def part(emu: str) -> ConvolutionPart:
        if emu in location:
            return location[emu]
        return (INPUT, input_emus.index(emu))

    edges = {k: [] for k in sizes}
    constants = {k: {} for k in sizes}
    convolutions = {k: {} for k in sizes}
    for emu_reaction in emu_reactions:
        stoich = emu_reaction.emu_stoichiometry
        product = next(e for e, c in stoich.items() if c > 0)
        if product not in location:
            continue
        reactants = sorted(e for e, c in stoich.items() if c < 0)
        k = emu_size(product)
        parts = tuple(sorted(part(e) for e in reactants))
        if len(parts) == 1 and parts[0][0] != INPUT:
            source = ("state", parts[0][1])
        elif all(b == INPUT for b, _ in parts):
            mid = convolve(*(input_mids[i] for _, i in parts))
            constants[k].setdefault(parts, mid)
            source = ("constant", list(constants[k]).index(parts))
        else:
            convolutions[k].setdefault(parts, None)
            source = ("convolution", list(convolutions[k]).index(parts))
        rxn = reaction_ids.index(emu_reaction.reaction_id)
        edges[k].append((location[product][1], source, rxn, stoich[product]))

    blocks = []
    for k in sizes:
        n_emu, n_const = len(block_emus[k]), len(constants[k])
        offset = {"state": 0, "constant": n_emu, "convolution": n_emu + n_const}
        prod, src, rxn, coef = zip(*edges[k])
        src_idx = [offset[kind] + i for kind, i in src]
        const = np.array(list(constants[k].values()), dtype=float)
        blocks.append(
            EMUBlock(
                size=k,
                emus=tuple(block_emus[k]),
                constant_sources=const.reshape(n_const, k + 1),
                convolutions=tuple(convolutions[k]),
                prod_idx=np.array(prod, dtype=int),
                src_idx=np.array(src_idx, dtype=int),
                rxn_idx=np.array(rxn, dtype=int),
                coef=np.array(coef, dtype=float),
            )
        )
    emu_network = EMUNetwork(
        reaction_ids, tuple(blocks), tuple(input_emus), input_mids
    )
    check_inflows(emu_network, network)
    return emu_network


def check_inflows(emu_network: EMUNetwork, network: ReactionNetwork) -> None:
    """Check that every EMU's inflows match its compound's production.

    Each reaction must feed an EMU at the rate it produces the EMU's
    compound, otherwise the labelling balance and the mass balance disagree.
    """
    production = defaultdict(float)
    for reaction in network.reactions:
        for compound, patterns in reaction.stoichiometry.items():
            made = sum(c for c in patterns.values() if c > 0)
            production[compound, reaction.id] += made
    for block in emu_network.blocks:
        inflow = defaultdict(float)
        for p, r, c in zip(block.prod_idx, block.rxn_idx, block.coef):
            inflow[p, r] += c
        for row, emu in enumerate(block.emus):
            compound = split_emu_id(emu)[0]
            expected = np.array(
                [production[compound, r] for r in emu_network.reactions]
            )
            found = np.array(
                [inflow[row, r] for r in range(len(emu_network.reactions))]
            )
            if not np.allclose(found, expected):
                msg = (
                    f"EMU {emu} is fed at rates {found} per unit flux, but "
                    f"its compound is produced at rates {expected}."
                )
                raise ValueError(msg)
