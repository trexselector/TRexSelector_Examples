# Demo 05: Dummy Distribution Comparison

## Purpose

The demo compares the **dummy distributions** of the Terminating-Random Experiments (T-Rex) selector, the
distributions from which the injected dummy (null) variables are drawn. It runs across three base solvers, with the
L-loop strategy fixed at **STANDARD**.

- **TLARS**, the equiangular least-angle regression (LARS) path.
- **TOMP** and **TAFS** with `rho_afs = 0.3`, greedy forward selection.

The dummies are centered and L2-normalized before they enter the solver, so their *scale* is immaterial. The demo
probes whether the *shape* (tail weight, discreteness, skewness, sparsity, cross-column dependence) affects the false
discovery rate (FDR), the true positive rate (TPR) and the calibrated dummy multiplier `L` and stopping time `T`.

The demo is the R port of [the C++ demo 05](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_05_mc_sim_dummy_distributions/README.md).

---

## Data Generation Parameters

`dgp_gauss_snr` — independent and identically distributed (i.i.d.) Gaussian design, `y = X beta + eps` calibrated
to a signal-to-noise ratio (SNR).
High-dimensional config: `n = 300`, `p = 1000`, `s = 10`, `tFDR = 0.1`, fixed
coefficients `beta_j = 1`. The support is a random size-`s` subset redrawn per trial
via `make_support_random(s, p, seed = trial_seed)` (the `block_support = TRUE`
contiguous-block variant is available but its call is commented out). SNR grid
`{0.1, 0.2, 0.5, 0.6, 1.0, 2.0, 5.0}` (7 values, as the C++ demo),
`num_MC = 200` per solver x distribution x SNR.

The *design* is the suite's shared one and stays fixed across the sweep —
independent columns, empirical column-correlation essentially the identity — so
the only thing varying below is the distribution of the injected dummies:

![Design-matrix correlation of the shared i.i.d. Gaussian DGP (natural order, no clustering)](../dgp_corr_plots/trex_gauss.png)

The solver sweep (`SOLVERS`) is the outer loop, and one `.txt` + `.csv` file pair is
written per solver, with the lowercased solver name in the stem
(`..._{tlars,tomp,tafs}_random_support`).

---

## Distributions Compared

`DISTRIBUTIONS` — **12 rows**, each built with `trex_dummy_distribution()` and passed
to `trex_control(dummy_distribution = ...)`:

- Normal — N(0, 1), the reference choice.
- Uniform — U(-sqrt(3), sqrt(3)), bounded with light tails.
- Rademacher — {-1, +1} equiprobable, discrete two-point.
- StudentT_df3 / StudentT_df5 — heavy tails (unit-variance scaled).
- Laplace — double exponential with heavier-than-normal tails.
- Gumbel — extreme-value, skewed (centered at 0).
- Triangle — bounded and symmetric, (-sqrt(6), 0, sqrt(6)).
- Logistic — tail weight between normal and Laplace.
- Mammen — asymmetric golden-ratio two-point distribution.
- SparseRad_s0.1 — constrained sparse Rademacher, sparsity `s = 0.1`.
- UnifSphere_d5 — uniform on the unit 5-sphere, so consecutive 5-column groups are
  dependent (norm constraint), a deliberate probe of the exchangeability axis.

**Note on the uniform sphere**: the library requests dummies in multiples of `p`, so the
sphere dimension must divide `p`. The default `dim = 3` would throw at `p = 1000`,
hence `dim = 5`.

Shared control per solver x distribution: `K = 20`, `max_dummy_multiplier = 10`,
`use_max_T_stop = TRUE`, `opt_thresh = 0.75`, `lloop_strategy = "STANDARD"`,
`tloop_max_stagnant_steps = 5`, `parallel_rnd_experiments = FALSE`, `use_memory_mapping = FALSE`,
`dummy_distribution` swept. The `tloop_stagnation_stop` option is left unset (AUTO — the
per-solver-family default). Reports averaged FDR, TPR, Avg L, Avg T per distribution x
SNR (`track_L_T = TRUE`). Monte Carlo (MC) trials run in parallel over `num_cores`
workers (first command-line argument, else `TREX_NUM_WORKERS`, else 8).

---

## Expected Pattern

In the
[C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_05_mc_sim_dummy_distributions/README.md)
all twelve rows keep the FDR at or below `tFDR` for all three solvers (at most 0.080), the TPR curves overlap, and the
highest FDR cell of the dependent UnifSphere_d5 rows is reached by i.i.d. rows as well.

---

## Results

The recorded numbers come from a reduced run with 25 Monte Carlo trials per cell on library commit f4424a5f
(C++ 1.1.0, R 2.1.0, Python 1.1.0), while the full setting of the demo is 200. The reduced run took 69 min on
8 workers.

This R run shows the same pattern. `./generate_plots.sh` renders a cross-solver
comparison grid plus one figure set per base solver through the shared ggplot2
plotter [`../trex_plt_utils.R`](../trex_plt_utils.R), into
`simulation_results/plots/` as Portable Network Graphics (PNG) + Portable Document Format (PDF) files (this port
renders no interactive `.html` page).

### Cross-solver comparison grid

The headline figure — a 2x3 layout, rows = metric (FDR / TPR), columns = base
solver (TLARS / TOMP / TAFS), with all twelve dummy distributions drawn in every
panel. Colours are keyed to the distribution, so a distribution can be tracked
across solvers. The three FDR panels share one y-scale and the three TPR panels
share `[0, 1]`:

![FDR/TPR per base solver per dummy distribution, 2x3 comparison grid](simulation_results/plots/demo_trex_05_dummy_distributions_grid.png)

Within each column the twelve curves stay close together, and every value is under the target `tFDR = 0.1`. At
SNR 1.0 the twelve-distribution FDR spread is 0.031 (Rademacher and StudentT_df5) to 0.049 (Laplace) under TLARS,
0.011 (SparseRad_s0.1 and Uniform) to 0.028 (Logistic) under TOMP, and 0.015 (Mammen) to 0.027 (UnifSphere_d5) under
TAFS, so the distribution adds a spread of at most 0.018 at this SNR. The TPR at the same point is equally tight
(TLARS 0.71 to 0.76, TOMP 0.86 to 0.92, TAFS 0.86 to 0.91), and every distribution reaches 1.00 at SNR 5.0 under all
three solvers. The *level* depends on the solver and the SNR. Averaged over the twelve rows, the FDR of TLARS and TAFS
is highest at SNR 5 (0.052 and 0.048), where the rows reach 0.038 to 0.065 and 0.041 to 0.055, while TOMP stays at or
below 0.040 at every SNR. The deliberately dependent **UnifSphere_d5** row stays in the middle over the seven SNR
values, with mean FDR rank 5, 4 and 7 of 12 under TLARS, TOMP and TAFS. At SNR 1.0 it has 0.040 (TLARS), 0.020 (TOMP)
and 0.027 (TAFS), the last the highest of the twelve rows. Given that dummies are centered and L2-normalized before
entering the solver, the demo concludes that the dummy distribution is effectively a free parameter and that the
Normal default is justified.

Note that the ranking of distributions is *not* stable across solvers. At SNR 1.0 the TLARS minimum (Rademacher and
StudentT_df5) is not the TOMP minimum (SparseRad_s0.1 and Uniform) or the TAFS minimum (Mammen), and the maxima are
Laplace, Logistic and UnifSphere_d5. Mammen is the TAFS minimum at SNR 1.0 but sits in the middle under TLARS and
TOMP. The rows of one SNR share their 25 data sets, so the rows of a solver differ only through the dummies, and with
25 trials per cell their ranking changes from solver to solver and shows no ordering of the distributions.

### Agreement with C++

Per solver the FDR differs from the
[C++ run](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_05_mc_sim_dummy_distributions/README.md) by
0.014 to 0.017 on average over the 84 cells and the TPR by 0.014 to 0.015. The mean FDR over all cells of a solver
is 0.036, 0.021 and 0.027 here against 0.038, 0.022 and 0.029 in C++ for TLARS, TOMP and TAFS. The largest gap of a
whole SNR column is TLARS at SNR 5, where the twelve R rows reach 0.038 to 0.065 and the C++ rows 0.014 to 0.028. The
rows of one SNR share their 25 data sets in both languages, so a data set with a false selection moves all twelve rows
of an SNR together. The two languages draw different data sets from the same seeds.

### Per-solver figure sets

The usual overview (all twelve distributions on one FDR | TPR pair, linear
x-axis) plus a de-cluttered grouped 2x2 view that splits the distributions across
two columns. In the comma-separated values (CSV) output the "solver" column holds the distribution name, so the
distributions are the legend.

**TLARS**:

![TLARS: FDR and TPR versus SNR for all 12 dummy distributions](simulation_results/plots/demo_trex_05_dummy_distributions_results_n300_p1000_tlars_random_support_fdr_tpr_vs_snr.png)

![TLARS: FDR and TPR versus SNR, distributions split across a 2x2 grid](simulation_results/plots/demo_trex_05_dummy_distributions_results_n300_p1000_tlars_random_support_fdr_tpr_vs_snr_grouped.png)

**TOMP**:

![TOMP: FDR and TPR versus SNR for all 12 dummy distributions](simulation_results/plots/demo_trex_05_dummy_distributions_results_n300_p1000_tomp_random_support_fdr_tpr_vs_snr.png)

![TOMP: FDR and TPR versus SNR, distributions split across a 2x2 grid](simulation_results/plots/demo_trex_05_dummy_distributions_results_n300_p1000_tomp_random_support_fdr_tpr_vs_snr_grouped.png)

**TAFS** (`rho_afs = 0.3`):

![TAFS: FDR and TPR versus SNR for all 12 dummy distributions](simulation_results/plots/demo_trex_05_dummy_distributions_results_n300_p1000_tafs_random_support_fdr_tpr_vs_snr.png)

![TAFS: FDR and TPR versus SNR, distributions split across a 2x2 grid](simulation_results/plots/demo_trex_05_dummy_distributions_results_n300_p1000_tafs_random_support_fdr_tpr_vs_snr_grouped.png)

The grouped views are the ones to read when the overview curves overlap. With the
twelve rows split across two columns on a shared y-scale, "no systematic
deviation" is easier to confirm than on a single crowded panel.

---

## Running the Demo

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_05_mc_sim_dummy_distributions/demo_trex_05_mc_sim_dummy_distributions.R
```

Results are written to this demo's own `simulation_results/data/` folder as a `.txt` table
and a tidy `.csv` (the "solver" column holds the distribution name), stems
`demo_trex_05_dummy_distributions_results_n300_p1000_{tlars,tomp,tafs}_random_support`. The script sources
`../../../support_generators.R`, `../../../simulation_utils.R`, and `../trex_sim_utils.R`.
