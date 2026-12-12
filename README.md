# ewald-shells

Ewald electrostatics for periodic point charges in JAX, with forces from automatic differentiation and a
decomposition of the long-range force by **wavelength** (Fourier shell).

I wrote this as a small, self-contained version of a diagnostic I used in research on machine-learned
interatomic potentials. A model with long-range electrostatics was accurate on cells the size of its training
data but not on larger ones. Splitting its force error by Fourier shell showed the extra error at a wavelength
longer than any training cell, which pointed to missing electronic screening. The research code is unpublished;
this repository contains none of it, only the physics and the method.

## What it does

- `energy(pos, q, L)`: Ewald energy (real-space + reciprocal-space + self term) for a neutral system in a cubic box.
- `forces(pos, q, L)`: `-jax.grad(energy)`, so forces are exactly consistent with the energy.
- `shell_forces(pos, q, L)`: the reciprocal-space force split by shell |m|², shape `(n_shells, N, 3)`, with each
  shell's wavelength `L / |m|`. Closed form, checked against `jax.jacrev` of the per-shell energies.

Units: k_C = 1. With charges in e and lengths in Å, multiply energies by 14.399645 to get eV.

## Checks (`pytest`)

- the NaCl Madelung constant (1.747565) to 1e-9;
- the total energy does not depend on the Ewald splitting parameter;
- autodiff forces agree with central finite differences;
- the shell forces sum to the full long-range force, and each shell alone exerts zero net force;
- the closed-form shell forces match autodiff;
- scaling every charge by √s scales every shell's force by s (how a 1/ε∞ screening factor can be applied
  without touching the Ewald code).

## Example

`python examples/force_by_wavelength.py` builds a toy crystal of fluctuating local dipoles in boxes of 12, 16
and 20 Å and plots the RMS force carried by each shell:

![RMS long-range force per Fourier shell](docs/force_by_wavelength.png)

A box holds no wave longer than its side, so each larger box adds new long-wavelength shells, and these carry
forces comparable to the largest ones. A model fitted only on 12 Å cells has never seen the λ = 16 Å shell.
The fall-off below ~4 Å reflects the Ewald split: that part of the force sits in the real-space term.

## Install

```bash
pip install -e ".[examples,test]"
pytest
```
