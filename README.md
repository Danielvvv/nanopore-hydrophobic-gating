# nanopore-hydrophobic-gating
Analysis scripts for "Architecture-dependent vapour nucleation governs hydrophobic gating in nanopores"

Molecular dynamics simulations were performed with
[LAMMPS](https://www.lammps.org) (SPC/E water, rigid walls; see
Methods and Supplementary Note 1 of the manuscript for full
protocols). This repository contains the custom analysis code for
state-lifetime statistics and the transition-path sampling /
committor workflow.

## Contents

| File | Purpose | Related to |
|---|---|---|
| `fit_state_lifetimes.py` | Open/closed state classification (Schmitt trigger, thresholds 0.65/0.25), lifetime extraction with censoring, censored maximum-likelihood fits (single-exponential, lognormal, biexponential), AIC/AICc/BIC model selection, Kaplan-Meier curves, bootstrap selection stability | Fig. 2c-d; Supplementary Figs. 3-4; Supplementary Note 2 |
| `aimless_shooting.py` | Three-point aimless shooting (Peters & Trout, 2006) driver for LAMMPS: harvests wetting-dewetting transition paths, records shooting-point collective variables and branch endpoints; supports checkpoint/restart | Fig. 3; Methods |
| `committor.in` | LAMMPS input for a single committor trial: fresh Maxwell-Boltzmann velocities, propagation with `fix halt` until the hydrated (A) or dewetted (B) basin is reached | Fig. 3; Methods |

## Usage

### Lifetime analysis

    python lifetime_analysis/fit_state_lifetimes.py pore_number.txt \
        --dt 0.5 --open-th 0.65 --close-th 0.25 --bootstrap 500

Input: normalized pore water density trajectory, n(t)/n_bulk
(single column, or column 2 of a multi-column file). Defaults match
the manuscript.

### Transition-path sampling

    python tps_committor/aimless_shooting.py --dump seed.dump \
        --n-shoot 100 --mpi-cmd mpirun --mpi-nproc 31 --lmp lmp_mpi

Requires a seed reactive trajectory, a LAMMPS data file and the
force-field/order-parameter include files (parameters as in
Supplementary Table 1).

### Committor trial

    lmp_mpi -i tps_committor/committor.in \
        -var DATAFILE ts_candidate.data -var SEED 48271

For each candidate configuration, 50 trials with different seeds are
run; the committor p_B is the fraction ending in basin B, and
configurations with 0.3 <= p_B <= 0.7 are retained as transition
states. Writes `state_${DATAFILE}_${SEED}.dat` (A/B/I). Note:
`pore_radii_eff`, region bounds and the wall-oxygen `pair_coeff`
(wettability) must be set to match the pore geometry and contact
angle under analysis.

## Requirements

- Python 3.8+ with NumPy, SciPy, pandas, Matplotlib
- LAMMPS (MPI build) for TPS and committor runs

## Other materials

Additional inputs and scripts (well-tempered metadynamics / Colvars
configurations, free-energy post-processing, critical-nucleus geometry
extraction, line-tension decomposition, production-run inputs) are
available from the corresponding authors upon reasonable request.
All simulation parameters are fully specified in the Methods and
Supplementary Information of the manuscript.

## Contact

Yanchen Wu (yanchenw@buaa.edu.cn), Huawei Chen (chenhw75@buaa.edu.cn)
