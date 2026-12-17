# Demo 01: Single-Run Classical T-Rex Selector

## Purpose

The demo shows the basic usage of the Terminating-Random Experiments (T-Rex) selector and its output format on a
single random draw, with the TLARS base solver. It runs two contrasting scenarios to show the reporting of the
internal T-Rex diagnostics. It is the R port of
[the C++ demo 01](../../../../../cpp/trex_selector_methods/ad/trex_core/demo_trex_01_single_run/README.md).

---

## Data Generation Parameters

`dgp_gauss_snr` builds an independent and identically distributed (i.i.d.) Gaussian design `X ~ N(0,1)` and
`y = X beta + eps` with noise calibrated to a target signal-to-noise ratio (SNR).

- Fixed true support `TRUE_SUPPORT_P1 = c(28, 150, 44, 129, 43, 5)`, 1-based, while the C++ 0-based set is
  `{27, 149, 43, 128, 42, 4}`.
- Fixed coefficients `beta_j = 1` (`amplitude = 1`), `SNR = 1.0`, `tFDR = 0.1`.
- Data seed `58` and selector seed `42`.

Two dimension settings run.

- High-dimensional (`p > n`): `n = 150`, `p = 300` — run first (as in C++).
- Low-dimensional (`n > p`): `n = 5000`, `p = 1000` — run second.

The design columns are drawn independently, so the design carries no correlation structure, and its empirical
column-correlation matrix is essentially the identity.

![Design-matrix correlation of the shared i.i.d. Gaussian DGP (natural order, no clustering)](../dgp_corr_plots/trex_gauss.png)

---

## Control Parameters

`trex_control(tFDR = 0.1, solver_type = "TLARS", K = 20, max_dummy_multiplier = 10,
use_max_T_stop = TRUE, opt_thresh = 0.75, lloop_strategy = "STANDARD",
tloop_stagnation_stop = FALSE, tloop_max_stagnant_steps = 5, parallel_rnd_experiments = FALSE,
use_memory_mapping = FALSE, lambda2 = 0.1, rho_afs = 0, ncgmp_variant = 0, seed = 42, verbose = TRUE)` —
every option explicit, taken from the C++ reference.

---

## What It Computes

- Part 1 (`trx_01_part_01()`, switched by `run_part_01`): one `trex_selector(X, y, ctrl)$select()` per dimension
  setting.
- `.print_single_run` reports the selected indices, the true positive proportion (TPP), the false discovery
  proportion (FDP), and the internal T-Rex statistics `Phi_prime` and `Phi_mat` (printed sparsely), `FDP_hat_mat`,
  `R_mat`, and the voting grid.

This is not a Monte Carlo study. Results are from a single seed, and the recorded files come from a run on library
commit f4424a5f (C++ 1.1.0, R 2.1.0, Python 1.1.0).

---

## Running the Demo

```bash
Rscript R/trex_selector_methods/ad/trex_core/demo_trex_01_single_run/demo_trex_01_single_run.R
```

The output goes to the console and, for each dimension setting, to
`simulation_results/data/d01_trex_basic_n{n}_p{p}.txt`. The script sources the shared
`../../../support_generators.R` and `../trex_sim_utils.R`.
