import jax.numpy as jnp
import numpy as np
import pytest

from ewald_shells.ewald import default_alpha, default_mmax, energy, forces, real_energy, shell_forces

MADELUNG_NACL = 1.747564594633


def nacl_cell(a=1.0):
    na = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
    cl = [(.5, 0, 0), (0, .5, 0), (0, 0, .5), (.5, .5, .5)]
    pos = a * jnp.array(na + cl, dtype=float)
    q = jnp.array([1.0] * 4 + [-1.0] * 4)
    return pos, q, a


def random_neutral(n=12, L=7.0, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=n)
    q -= q.mean()
    return jnp.array(rng.uniform(0, L, (n, 3))), jnp.array(q), L


def test_nacl_madelung_constant():
    pos, q, a = nacl_cell()
    # 4 ion pairs, each with energy -M / r0, nearest-neighbour distance r0 = a / 2
    assert float(energy(pos, q, a)) == pytest.approx(-4 * MADELUNG_NACL / (a / 2), rel=1e-9)


def test_energy_independent_of_splitting_parameter():
    pos, q, L = random_neutral()
    e = [float(energy(pos, q, L, alpha=c / L)) for c in (4.0, 5.0, 6.0)]
    assert e[0] == pytest.approx(e[1], rel=1e-7) and e[2] == pytest.approx(e[1], rel=1e-7)


def test_autodiff_forces_match_finite_differences():
    pos, q, L = random_neutral(n=6)
    F, h = np.asarray(forces(pos, q, L)), 1e-5
    for i, c in [(0, 0), (2, 1), (5, 2)]:
        dp = jnp.zeros_like(pos).at[i, c].set(h)
        fd = -(float(energy(pos + dp, q, L)) - float(energy(pos - dp, q, L))) / (2 * h)
        assert F[i, c] == pytest.approx(fd, rel=1e-6, abs=1e-9)


def test_shell_forces_sum_to_long_range_force_and_conserve_momentum():
    pos, q, L = random_neutral()
    alpha = default_alpha(L)
    Fs, lam = shell_forces(pos, q, L)
    real_F = -__import__("jax").grad(real_energy)(pos, q, L, alpha)
    assert np.allclose(Fs.sum(0) + real_F, forces(pos, q, L), atol=1e-10)
    assert np.allclose(Fs.sum(1), 0.0, atol=1e-10)           # each shell alone exerts no net force
    assert lam[0] == pytest.approx(L)                          # longest shell: lambda = L


def test_closed_form_shell_forces_match_autodiff():
    import jax
    pos, q, L = random_neutral(n=5)
    alpha = default_alpha(L)
    mmax = default_mmax(L, alpha)
    from ewald_shells.ewald import shell_energies
    F_ad = -jax.jacrev(shell_energies)(pos, q, L, alpha, mmax)
    F, _ = shell_forces(pos, q, L)
    assert np.allclose(F, F_ad, atol=1e-12)


def test_charge_rescaling_scales_every_shell_by_s():
    # The screening trick: multiply all charges by sqrt(s) to scale the electrostatic energy by s = 1 / eps_inf.
    pos, q, L = random_neutral()
    s = 1 / 6.8
    F1, _ = shell_forces(pos, q, L)
    Fs, _ = shell_forces(pos, q * np.sqrt(s), L)
    assert np.allclose(Fs, s * F1, atol=1e-12)
