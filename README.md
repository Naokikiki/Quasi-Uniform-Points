# Space-Filling Lattice Designs for Computer Experiments

[![arXiv](https://img.shields.io/badge/arXiv-2602.15390-b31b1b.svg)](https://arxiv.org/abs/2602.15390)

This repository contains the code and numerical experiments for the paper:

> **Space-filling lattice designs for computer experiments**  
> Naoki Sakai, Takashi Goda  
> arXiv: [2602.15390](https://doi.org/10.48550/arXiv.2602.15390)

We investigate the construction of space-filling designs for computer experiments, characterized by the quasi-uniformity criterion that integrates covering and separation radii. We propose two construction algorithms based on quasi-Monte Carlo (QMC) lattice point sets:

1. **Explicit Rank-1 Lattice** — generates rank-1 lattice point sets as an approximation of quasi-uniform Kronecker sequences, where the generating vector is determined explicitly.
2. **Korobov Lattice** — employs the LLL basis reduction algorithm to identify the generating parameter that ensures quasi-uniformity.

The numerical study compares the proposed designs against Halton/Sobol' sequences, random points, and a **maximin Latin hypercube design**. Beyond verifying the optimal separation-radius decay, it (i) shows the separation radius controls the **condition number** of the kernel matrix, and (ii) evaluates approximation quality in Gaussian process regression across a range of test functions.

## Repository Structure

### Package: `lattice_qmc/`

| File | Description |
|------|-------------|
| `korobov.py` | Korobov lattice construction with LLL-based parameter optimization |
| `explicit_rank1.py` | Explicit rank-1 lattice construction via Kronecker sequence approximation |
| `utils.py` | Utility functions (prime generation, separation radius computation, LLL reduction, etc.) |
| `baselines.py` | Maximin Latin hypercube design (`maximin_lhd`, used as a baseline design by every experiment) and the Matérn-5/2 Gram matrix (`matern52_gram`, used by the conditioning study) |

### Experiments

The numerical experiments are organized to match **Section 4** of the paper.

#### Section 4.1: Empirical Properties of Two Constructions

| Notebook | Section | Description |
|----------|---------|-------------|
| `experiments_04_01_01_parameter_sequences.ipynb` | §4.1.1 | **Construction parameters and the number of points.** Examines how the choice of parameters relates to the number of points in each construction. Generates the point-count tables: comparison of point counts for the explicit construction with different primes *p* and dimensions *d*, and optimal Korobov parameters *a\** for selected primes. |
| `experiments_04_01_02_upper_bound.ipynb` | §4.1.2 | **Bounds on mesh ratio.** Numerically examines how the upper bound *d√d / (λ₁(Λ) λ₁(Λ⊥))* behaves as a function of *N*. Confirms that both constructions maintain bounded mesh ratios across all tested dimensions (*d* = 2, 3, 5, 7). |
| `experiments_04_01_03_separation_radius.ipynb` | §4.1.3 | **Separation radius.** Verifies that both lattice constructions attain the optimal decay rate Θ(*N*⁻¹ᐟᵈ) for the separation radius, while a maximin Latin hypercube design, Halton, Sobol', and random points deviate from this optimal rate. |
| `experiments_04_01_04_condition_number.ipynb` | §4.1.4 | **Conditioning of the kernel matrix.** Plots the spectral condition number of the Matérn-5/2 Gram matrix vs *N* for all six designs (*d* = 2, 3, 5, 7), validating that a larger separation radius yields a better-conditioned kernel matrix. |

#### Section 4.2: Gaussian Process Regression

| Notebook | Section | Description |
|----------|---------|-------------|
| `experiments_04_02_03_gpr_2d.ipynb` | §4.2 | **GPR in 2D.** Evaluates GPR performance using the Franke function, Arctan function, Gaussian peak, and oscillatory function on [0,1]². Uses Gauss–Legendre quadrature (50 nodes/dim) for *L*² error computation. |
| `experiments_04_02_03_gpr_3d.ipynb` | §4.2 | **GPR in 3D.** Evaluates GPR performance using two Genz family functions (Continuous and Gaussian) on [0,1]³. Uses Monte Carlo integration (10,000 samples) for *L*² error computation. |
| `experiments_04_02_03_gpr_5d.ipynb` | §4.2 | **GPR in 5D.** Evaluates GPR performance using the pairwise trigonometric function **and the Genz Continuous / Gaussian functions** on [0,1]⁵. Uses Monte Carlo integration (10,000 samples) for *L*² error computation. |
| `experiments_04_02_03_gpr_7d.ipynb` | §4.2 | **GPR in 7D.** Evaluates GPR performance using the pairwise trigonometric function **and the Genz Continuous / Gaussian functions** on [0,1]⁷. Uses Monte Carlo integration (10,000 samples) for *L*² error computation. |

All GPR experiments compare six types of point sets (Korobov lattice, explicit rank-1 lattice, Halton sequence, Sobol' sequence, maximin Latin hypercube design, and random sampling) using a Matérn kernel (ν = 2.5) with observation noise σ_noise = 0.05, averaged over 100 independent noise realizations.

The Korobov and explicit rank-1 lattices are the only designs that deterministically contain the origin (the *n*=0 point), whereas QMCPy randomizes (scrambles) the Halton/Sobol' sequences by default. To place all designs on an equal footing, the GPR experiments apply a fixed toroidal half-shift `(x + 0.5) mod 1` to the two lattice designs; this leaves their separation/covering radii (hence quasi-uniformity) unchanged.

### Helper module

`lattice_qmc/baselines.py` provides the two helpers the experiments import: the
maximin Latin hypercube design (`maximin_lhd`) and the Matérn-5/2 Gram matrix
(`matern52_gram`).

**Test functions are defined inline in each notebook, not imported from
`baselines.py`.** The module also carries reference implementations of the Genz
and pairwise-trigonometric functions, but no notebook uses them, and
`baselines.genz_continuous` uses different coefficients from the notebooks
(`c` rescaled to sum to 2*d*, versus `c = linspace(1.5, 2.5, d)` in the
experiments). Read the notebook cell, not `baselines.py`, for the function
actually evaluated in each figure.

### Data

| File | Description |
|------|-------------|
| `data/korobov_optimal_parameters.npy` | Precomputed optimal Korobov parameters *a\** for selected primes and dimensions (generated by `experiments_04_01_01`) |

## Installation

All results in the paper were produced with **Python 3.13.13** and the exact package
versions pinned in [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

| Package | Version |
|---------|---------|
| numpy | 2.5.0 |
| scipy | 1.18.0 |
| scikit-learn | 1.9.0 |
| matplotlib | 3.11.0 |
| qmcpy | 2.3 |
| jupyter / nbconvert | 1.1.1 / 7.17.1 |

Pinning `qmcpy` matters: the Halton and Sobol' point sets are generated through
`qmcpy.Halton(d, seed=42)` / `qmcpy.Sobol(d, seed=42)`, and although the seed is
fixed, the scrambling implementation is version-dependent. A different `qmcpy`
release will shift every Halton/Sobol' curve.

`pandas` is additionally required by `experiments_04_01_01` and
`experiments_04_01_02` (see the note in `requirements.txt`).

> **Note on figures.** Image files (`*.png`, `*.pdf`) are git-ignored; the figures are regenerated by running the notebooks. The notebooks store their plots inline, so they render directly on GitHub.

## Runtime

Wall-clock times on a 4-core machine, with two notebooks executing concurrently
and each pinned to 2 BLAS threads (`OMP_NUM_THREADS=2`, etc.). The Gaussian
process experiments dominate: each configuration is fitted `N_TRIALS = 100`
times, once per noise realization.

| Notebook | Runtime | Measured |
|----------|---------|----------|
| `experiments_04_01_01_parameter_sequences.ipynb` | 10 min | reproduction run |
| `experiments_04_01_02_upper_bound.ipynb` | 7 s | reproduction run |
| `experiments_04_01_03_separation_radius.ipynb` | 1 min | reproduction run |
| `experiments_04_01_04_condition_number.ipynb` | 1 min | reproduction run |
| `experiments_04_02_03_gpr_2d.ipynb` | **10 h 52 min** | original run |
| `experiments_04_02_03_gpr_3d.ipynb` | **7 h 30 min** | original run |
| `experiments_04_02_03_gpr_5d.ipynb` | **2 h 0 min** | original run |
| `experiments_04_02_03_gpr_7d.ipynb` | 23 min | original run |

The four Section 4.1 notebooks were timed in a separate pass, from a clean clone
and a fresh virtual environment built from `requirements.txt`, while a Section
4.2 notebook was executing alongside them; treat them as indicative rather than
exact. The Section 4.2 timings come from the original full run that produced the
published figures.

Running the two heaviest notebooks concurrently in separate lanes, the full set
completes in roughly **11 hours** of wall-clock time.

To verify the pipeline quickly instead of reproducing the published numbers,
lower `N_TRIALS` (defined in the cell that also defines `fit_gpr` and
`NOISE_STD`, not in the configuration cell below it) — for example
`N_TRIALS = 5`. The runtime scales linearly in that parameter. Because
`N_TRIALS` is captured as a default argument when the experiment function is
defined, restart the kernel and run the notebook top to bottom after changing
it.

## Quick Start

```python
from lattice_qmc import KorobovLattice, ExplicitRank1Lattice

# Korobov lattice with optimal generator
lattice = KorobovLattice(d=3, N=127, generator=102)
points = lattice.points  # shape (127, 3) in [0, 1]^3

# Explicit rank-1 lattice
import numpy as np
p = 2
d = 3
alpha = np.array([p**(j/(d+1)) for j in range(1, d+1)])
lattice = ExplicitRank1Lattice(d=d, m=10, alpha=alpha)
points = lattice.points  # shape (Q, 3) in [0, 1]^3

# Maximin Latin hypercube baseline
from lattice_qmc.baselines import maximin_lhd
lhd_points = maximin_lhd(n=128, d=3, seed=2024)  # shape (128, 3) in [0, 1)^3
```

## Citation

```bibtex
@article{sakai2026space,
  title={Space-filling lattice designs for computer experiments},
  author={Sakai, Naoki and Goda, Takashi},
  journal={arXiv preprint arXiv:2602.15390},
  year={2026}
}
```

## License

MIT License
