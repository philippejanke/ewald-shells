"""Ewald electrostatics for point charges in a cubic periodic box.

Forces come from automatic differentiation of the energy, and the long-range
(reciprocal-space) energy and force can be split by Fourier shell, i.e. by
wavelength lambda = L / |m| for integer wave vectors m.

Units: Coulomb constant k_C = 1 (energy = charge^2 / length). With charges in e
and lengths in Angstrom, multiply energies by 14.399645 to get eV.
"""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erfc

jax.config.update("jax_enable_x64", True)


def default_alpha(L):
    """Splitting parameter: erfc(alpha * L) ~ 1.5e-12, so one image shell suffices in real space."""
    return 5.0 / L


def default_mmax(L, alpha, tol=27.0):
    """Smallest |m_i| cutoff with exp(-k^2 / 4 alpha^2) < exp(-tol) beyond it."""
    return int(np.ceil(np.sqrt(tol) * alpha * L / np.pi))


def wave_vectors(mmax):
    """Integer vectors m != 0 with |m_i| <= mmax, their |m|^2 shells, and each vector's shell index."""
    m = np.array([v for v in itertools.product(range(-mmax, mmax + 1), repeat=3) if any(v)])
    m2 = (m ** 2).sum(1)
    shells, index = np.unique(m2, return_inverse=True)
    return m, shells, index


def real_energy(pos, q, L, alpha, nimg=1):
    """Short-range part: 1/2 sum over pairs and periodic images of q_i q_j erfc(alpha r) / r."""
    shifts = L * jnp.asarray(list(itertools.product(range(-nimg, nimg + 1), repeat=3)), dtype=pos.dtype)
    d = pos[:, None, None, :] - pos[None, :, None, :] + shifts[None, None, :, :]
    same = jnp.eye(len(q), dtype=bool)[:, :, None] & jnp.all(shifts == 0, axis=-1)[None, None, :]
    r = jnp.sqrt(jnp.sum(d ** 2, axis=-1) + same)           # +1 on excluded i=j, n=0 terms keeps gradients finite
    pair = jnp.where(same, 0.0, erfc(alpha * r) / r)
    return 0.5 * jnp.sum(q[:, None, None] * q[None, :, None] * pair)


def shell_energies(pos, q, L, alpha, mmax):
    """Reciprocal-space energy of each Fourier shell |m|^2 (array over shells); their sum is the full term."""
    m, shells, index = wave_vectors(mmax)
    k = 2 * jnp.pi * jnp.asarray(m, dtype=pos.dtype) / L
    k2 = jnp.sum(k ** 2, axis=1)
    phase = pos @ k.T                                         # (N, n_k)
    S2 = jnp.sum(q[:, None] * jnp.cos(phase), 0) ** 2 + jnp.sum(q[:, None] * jnp.sin(phase), 0) ** 2
    terms = 2 * jnp.pi / L ** 3 * jnp.exp(-k2 / (4 * alpha ** 2)) / k2 * S2
    return jax.ops.segment_sum(terms, jnp.asarray(index), num_segments=len(shells))


def energy(pos, q, L, alpha=None, mmax=None):
    """Total Ewald energy of a neutral system: real + reciprocal + self."""
    alpha = default_alpha(L) if alpha is None else alpha
    mmax = default_mmax(L, alpha) if mmax is None else mmax
    self_term = -alpha / jnp.sqrt(jnp.pi) * jnp.sum(q ** 2)
    return real_energy(pos, q, L, alpha) + jnp.sum(shell_energies(pos, q, L, alpha, mmax)) + self_term


def forces(pos, q, L, alpha=None, mmax=None):
    """F = -dE/dR by reverse-mode autodiff."""
    return -jax.grad(energy)(pos, q, L, alpha, mmax)


def shell_forces(pos, q, L, alpha=None, mmax=None):
    """Reciprocal-space force split by shell: (n_shells, N, 3), plus each shell's wavelength L / |m|.

    Closed form of -d(shell energy)/dR (jax.jacrev gives the same, see the tests, but needs one backward pass
    per shell): with E_k = C_k |S_k|^2, F_i(k) = 2 C_k q_i k [sin(k.r_i) Re S_k - cos(k.r_i) Im S_k].
    """
    alpha = default_alpha(L) if alpha is None else alpha
    mmax = default_mmax(L, alpha) if mmax is None else mmax
    m, shells, index = wave_vectors(mmax)
    k = 2 * jnp.pi * jnp.asarray(m, dtype=pos.dtype) / L
    k2 = jnp.sum(k ** 2, axis=1)
    C = 2 * jnp.pi / L ** 3 * jnp.exp(-k2 / (4 * alpha ** 2)) / k2
    c, s = jnp.cos(pos @ k.T), jnp.sin(pos @ k.T)              # (N, n_k)
    re, im = q @ c, q @ s
    amp = 2 * C * q[:, None] * (s * re - c * im)              # (N, n_k)
    F = jax.ops.segment_sum(amp.T[:, :, None] * k[:, None, :], jnp.asarray(index), num_segments=len(shells))
    return F, L / np.sqrt(shells)
