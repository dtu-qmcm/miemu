"""JAX configuration for miemu.

Importing this module enables JAX's 64-bit mode.  This is a **process-global**
flag: it must be set before any JAX array is created, and it affects every
other piece of JAX code running in the same interpreter.

miemu needs it.  The EMU cascade solves ``A(v)·X = B(v)·Y`` size by size,
feeding each solution into the next size's ``Y`` matrix, so rounding error
compounds; JAX's float32 default is not enough to reproduce the reference
MIDs to the 1e-10 the test suite asserts.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402  (must follow the x64 config)

__all__ = ["jax", "jnp"]
