"""Simulating isotopically stationary labelling with JAX.

At isotopic steady state each EMU's MID equals the flux-weighted average of
the MIDs that feed it. Solving the blocks in increasing size turns that into
one linear system per block, whose sources come from inputs and from blocks
already solved.
"""

from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np

from miemu.emu_network import INPUT, EMUNetwork


def simulate_stationary(
    network: EMUNetwork, fluxes: jax.Array
) -> tuple[jax.Array, ...]:
    """Simulate the MIDs of every simulated EMU at isotopic steady state.

    A singular balance gives NaNs rather than an error, so that the function
    can be jitted.

    Parameters
    ----------
    network : EMUNetwork
        The EMU network.
    fluxes : jax.Array
        One-way fluxes, in the order of `network.reactions`.

    Returns
    -------
    tuple[jax.Array, ...]
        One array of MIDs per block, of shape (n_emu, size + 1).
    """
    solved = []

    def mid_of(part):
        block, row = part
        if block == INPUT:
            return jnp.asarray(network.input_mids[row])
        return solved[block][row]

    for block in network.blocks:
        n_emu = len(block.emus)
        w = block.coef * fluxes[block.rxn_idx]
        internal = np.flatnonzero(block.src_idx < n_emu)
        external = np.flatnonzero(block.src_idx >= n_emu)
        convolutions = [
            reduce(jnp.convolve, map(mid_of, parts))
            for parts in block.convolutions
        ]
        sources = jnp.concatenate(
            [jnp.asarray(block.constant_sources)]
            + ([jnp.stack(convolutions)] if convolutions else [])
        )
        total_inflow = jax.ops.segment_sum(
            w, block.prod_idx, num_segments=n_emu
        )
        a = (
            jnp.diag(total_inflow)
            .at[block.prod_idx[internal], block.src_idx[internal]]
            .add(-w[internal])
        )
        b = jax.ops.segment_sum(
            w[external, None] * sources[block.src_idx[external] - n_emu],
            block.prod_idx[external],
            num_segments=n_emu,
        )
        solved.append(jnp.linalg.solve(a, b))
    return tuple(solved)


def get_mid(
    network: EMUNetwork, mids: tuple[jax.Array, ...], emu_id: str
) -> jax.Array:
    """Get one EMU's simulated MID."""
    block, row = network.locate(emu_id)
    return mids[block][row]
