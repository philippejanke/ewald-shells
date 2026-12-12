"""Where does the long-range force live? Split it by wavelength for a toy dipolar crystal.

A simple-cubic lattice (spacing a = 4 A) of +Z / -Z ion pairs, each pair displaced by a small random
vector, i.e. a crystal of fluctuating local dipoles. For boxes of 3, 4 and 5 cells we compute the RMS
reciprocal-space force carried by each Fourier shell and plot it against the shell's wavelength.

A box of side L holds no wave longer than L. Going from 12 A to 16 A adds a shell at lambda = 16 A that a
model fitted only on 12 A boxes has never seen, and that new shell carries a force comparable to the largest
ones (the Ewald weight exp(-k^2 / 4 alpha^2) / k^2 favours long waves; the peak near 4 A is the lattice). All boxes use the same alpha, so the
short-wavelength fall-off is the Ewald split (that force sits in the real-space term), not physics. Usage: python examples/force_by_wavelength.py [--out shells.png]
"""
import argparse

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ewald_shells import shell_forces

A, Z, SIGMA = 4.0, 2.0, 0.15        # lattice spacing (A), ion charge (e), dipole displacement scale (A)
ALPHA = 5.0 / 12.0                   # one Ewald split (1/A) for every box, so the shells are comparable


def dipole_crystal(n, seed=0):
    rng = np.random.default_rng(seed)
    sites = A * np.array(np.meshgrid(*[np.arange(n)] * 3, indexing="ij")).reshape(3, -1).T
    minus = sites + A / 2 + rng.normal(scale=SIGMA, size=sites.shape)
    pos = np.concatenate([sites, minus])
    q = np.concatenate([np.full(len(sites), Z), np.full(len(sites), -Z)])
    return jnp.array(pos), jnp.array(q), n * A


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="force_by_wavelength.png")
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for n in (3, 4, 5):
        pos, q, L = dipole_crystal(n)
        F, lam = shell_forces(pos, q, L, alpha=ALPHA)
        rms = np.sqrt((np.asarray(F) ** 2).sum(-1).mean(-1)) * 14.399645   # eV / A
        keep = lam > 2.5
        ax.plot(lam[keep], rms[keep], "o-", ms=3, label=f"L = {L:.0f} A")
        print(f"L = {L:4.0f} A: longest shell lambda = {lam[0]:.1f} A carries "
              f"{rms[0]:.3f} eV/A RMS; largest shell force {rms.max():.3f} eV/A at lambda = {lam[np.argmax(rms)]:.1f} A")
    ax.axvline(12, color="0.6", ls=":", lw=1)
    ax.set_xlabel("wavelength L / |m| (A)")
    ax.set_ylabel("RMS force per shell (eV/A)")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
